// Round 5 Track A - Task 3:
// Exact F_p projection image H(F_p) subset P^4(F_p) of non-symmetric dist >= 16
// (and general B != 0) solutions for p in {17, 19, 23}.
// Measures |H(F_p)| / |P^4(F_p)|, centralizer symmetry, rank-drop / L1-L2 overlap,
// and tests exact rank of degree 1..6 homogeneous monomial evaluation matrices over F_p!
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Rem3 {
    uint8_t a, b, c;
};

// pi = [3, 0, 2, 4, 1], pi_inv = [1, 4, 2, 0, 3]
// tau(r, c) = (pi[c], pi_inv[r])
static constexpr int TAU_PERM[25] = {
    16,  1, 11, 21,  6,
    19,  4, 14, 24,  9,
    17,  2, 12, 22,  7,
    15,  0, 10, 20,  5,
    18,  3, 13, 23,  8
};

struct ProjFpSolver {
    int p;
    int S2;
    int inv2;
    std::vector<std::array<int, 2>> sq_roots;
    std::vector<int> n_roots;
    std::vector<int> inv_table;

    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<uint64_t> adj_mask;

    // P^4(F_p) indexing: total size = 1 + p + p^2 + p^3 + p^4
    uint32_t p4_size;
    uint32_t lead_off[5];
    std::vector<uint32_t>& hit_ge16;   // reference to shared counts across S2 classes
    std::vector<uint32_t>& hit_maxdist; // max dist seen at each B in P^4
    std::vector<uint32_t>& hit_all_nzB; // all B != 0 solutions (any dist)

    uint64_t sols_found = 0;
    uint64_t sols_ge16 = 0;
    uint64_t sols_ge16_B0 = 0; // should be 0!

    inline int modp(int x) const {
        int r = x % p;
        return r < 0 ? r + p : r;
    }

    inline int pair_id(int u, int v) const {
        if (u > v) std::swap(u, v);
        return u * (2 * p - u + 1) / 2 + (v - u);
    }

    inline const Rem3* get_pair_begin(int u, int v, uint32_t& cnt) const {
        int pid = pair_id(u, v);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        cnt = e - s;
        return pair_data.data() + s;
    }

    inline int p4_index(const int b[5]) const {
        int lead = -1;
        for (int i = 0; i < 5; ++i) {
            if (b[i] != 0) { lead = i; break; }
        }
        if (lead < 0) return -1;
        int iv = inv_table[b[lead]];
        uint32_t idx = lead_off[lead];
        uint32_t mul = 1;
        for (int i = 4; i > lead; --i) {
            int c = (b[i] * iv) % p;
            idx += (uint32_t)c * mul;
            mul *= (uint32_t)p;
        }
        return (int)idx;
    }

    ProjFpSolver(int p_, int s2_, std::vector<uint32_t>& h16, std::vector<uint32_t>& hmd, std::vector<uint32_t>& hnz)
        : p(p_), S2(s2_), hit_ge16(h16), hit_maxdist(hmd), hit_all_nzB(hnz) {
        inv2 = (p + 1) / 2;
        inv_table.assign(p, 0);
        inv_table[1] = 1;
        for (int i = 2; i < p; ++i) inv_table[i] = (p - (p / i) * inv_table[p % i] % p) % p;

        // Verify TAU_PERM matches pi=[3,0,2,4,1]
        const int pi[5] = {3, 0, 2, 4, 1};
        const int pi_inv[5] = {1, 4, 2, 0, 3};
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) {
                int expected = pi[c] * 5 + pi_inv[r];
                if (TAU_PERM[r * 5 + c] != expected) {
                    std::cerr << "TAU_PERM mismatch!\n";
                    std::exit(1);
                }
            }
        }

        uint32_t powp = 1;
        for (int lead = 4; lead >= 0; --lead) {
            // lead_off[4] = 0 (size 1), lead_off[3] = 1 (size p), ...
            // actually order doesn't matter as long as consistent:
            (void)powp;
        }
        lead_off[4] = 0;
        lead_off[3] = 1;
        lead_off[2] = 1 + (uint32_t)p;
        lead_off[1] = 1 + (uint32_t)p + (uint32_t)p * p;
        lead_off[0] = 1 + (uint32_t)p + (uint32_t)p * p + (uint32_t)p * p * p;
        p4_size = lead_off[0] + (uint32_t)p * p * p * p;

        sq_roots.assign(p, {0, 0});
        n_roots.assign(p, 0);
        for (int r = 0; r < p; ++r) {
            int q = (r * r) % p;
            if (n_roots[q] < 2) sq_roots[q][n_roots[q]++] = r;
        }

        adj_mask.assign(p, 0ULL);
        int num_pairs = p * (p + 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);
        std::vector<std::array<uint8_t, 5>> tuples;

        for (int a0 = 0; a0 < p; ++a0) {
            for (int a1 = a0; a1 < p; ++a1) {
                for (int a2 = a1; a2 < p; ++a2) {
                    int s3 = (a0 + a1 + a2) % p;
                    int q3 = (a0 * a0 + a1 * a1 + a2 * a2) % p;
                    int disc = modp(2 * (S2 - q3) - s3 * s3);
                    int nr = n_roots[disc];
                    for (int ir = 0; ir < nr; ++ir) {
                        int d = sq_roots[disc][ir];
                        int a3 = modp((-s3 - d) * inv2);
                        int a4 = modp((-s3 + d) * inv2);
                        if (a3 > a4 || a3 < a2) continue;
                        tuples.push_back({(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3, (uint8_t)a4});
                    }
                }
            }
        }

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    counts[pair_id(t[i], t[j])]++;
                    adj_mask[t[i]] |= (1ULL << t[j]);
                    adj_mask[t[j]] |= (1ULL << t[i]);
                }
            }
        }

        pair_off.resize(num_pairs + 1, 0);
        for (int i = 0; i < num_pairs; ++i) pair_off[i + 1] = pair_off[i] + counts[i];
        pair_data.resize(pair_off[num_pairs]);
        std::vector<uint32_t> wp = pair_off;

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    uint8_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t[k];
                    int pid = pair_id(t[i], t[j]);
                    pair_data[wp[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline uint64_t build_mask(const Rem3* ptr, uint32_t cnt) const {
        uint64_t m = 0;
        for (uint32_t k = 0; k < cnt; ++k) {
            m |= (1ULL << ptr[k].a) | (1ULL << ptr[k].b) | (1ULL << ptr[k].c);
        }
        return m;
    }

    inline void record_sol(const uint8_t g[25]) {
        uint64_t m = 0;
        for (int i = 0; i < 25; ++i) m |= (1ULL << g[i]);
        int dist = __builtin_popcountll(m);
        ++sols_found;

        // Project to B in U_pi^- using exact unimodular formula:
        // d[i] = (g[i] - g[TAU_PERM[i]]) mod p
        int d0  = modp((int)g[0]  - (int)g[TAU_PERM[0]]);
        int d6  = modp((int)g[6]  - (int)g[TAU_PERM[6]]);
        int d10 = modp((int)g[10] - (int)g[TAU_PERM[10]]);
        int d11 = modp((int)g[11] - (int)g[TAU_PERM[11]]);
        int d20 = modp((int)g[20] - (int)g[TAU_PERM[20]]);

        int b[5];
        b[1] = modp(-d0);
        b[2] = d6;
        b[4] = modp(d6 - d20);
        b[0] = modp(d11 + b[4]);
        b[3] = modp(d10 - b[4]);

        int pid = p4_index(b);
        if (pid >= 0) {
            hit_all_nzB[pid]++;
            if ((uint32_t)dist > hit_maxdist[pid]) hit_maxdist[pid] = (uint32_t)dist;
            if (dist >= 16) {
                ++sols_ge16;
                hit_ge16[pid]++;
            }
        } else {
            if (dist >= 16) ++sols_ge16_B0;
        }
    }

    void complete_x_skeleton(uint8_t g[25]) {
        uint32_t r0_cnt, r4_cnt, c0_cnt, c4_cnt, r1_cnt, r3_cnt, c1_cnt, c3_cnt;
        const Rem3* r0_ptr = get_pair_begin(g[0], g[4], r0_cnt);   if (!r0_cnt) return;
        const Rem3* r4_ptr = get_pair_begin(g[20], g[24], r4_cnt); if (!r4_cnt) return;
        const Rem3* c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);  if (!c0_cnt) return;
        const Rem3* c4_ptr = get_pair_begin(g[4], g[24], c4_cnt);  if (!c4_cnt) return;
        const Rem3* r1_ptr = get_pair_begin(g[6], g[8], r1_cnt);   if (!r1_cnt) return;
        const Rem3* r3_ptr = get_pair_begin(g[16], g[18], r3_cnt); if (!r3_cnt) return;
        const Rem3* c1_ptr = get_pair_begin(g[6], g[16], c1_cnt);  if (!c1_cnt) return;
        const Rem3* c3_ptr = get_pair_begin(g[8], g[18], c3_cnt);  if (!c3_cnt) return;

        uint64_t r1_mask = build_mask(r1_ptr, r1_cnt);
        uint64_t r3_mask = build_mask(r3_ptr, r3_cnt);
        uint64_t c0_mask = build_mask(c0_ptr, c0_cnt);
        uint64_t c1_mask = build_mask(c1_ptr, c1_cnt);
        uint64_t c3_mask = build_mask(c3_ptr, c3_cnt);
        uint64_t r4_mask = build_mask(r4_ptr, r4_cnt);
        uint64_t adj_x22 = adj_mask[g[12]];
        if (!(c0_mask & adj_x22)) return;

        int sum_6_16 = g[6] + g[16];
        int sq_6_16  = g[6] * g[6] + g[16] * g[16];

        for (uint32_t ir0 = 0; ir0 < r0_cnt; ++ir0) {
            const Rem3& r0 = r0_ptr[ir0];
            uint8_t r0v[3] = {r0.a, r0.b, r0.c};

            for (int idx1 = 0; idx1 < 3; ++idx1) {
                if (idx1 > 0 && r0v[idx1] == r0v[idx1 - 1]) continue;
                uint8_t x01 = r0v[idx1];
                if (!((c1_mask >> x01) & 1ULL)) continue;

                int idx_a = (idx1 + 1) % 3;
                int idx_b = (idx1 + 2) % 3;
                uint8_t va = r0v[idx_a], vb = r0v[idx_b];
                bool ab_ok = ((adj_x22 >> va) & 1ULL) && ((c3_mask >> vb) & 1ULL);
                bool ba_ok = (va != vb) && ((adj_x22 >> vb) & 1ULL) && ((c3_mask >> va) & 1ULL);
                if (!ab_ok && !ba_ok) continue;

                int s3 = (x01 + sum_6_16) % p;
                int q3 = (x01 * x01 + sq_6_16) % p;
                int disc = modp(2 * (S2 - q3) - s3 * s3);
                int nr = n_roots[disc];
                if (nr == 0) continue;

                for (int ir = 0; ir < nr; ++ir) {
                    int d = sq_roots[disc][ir];
                    uint8_t x21 = (uint8_t)modp((-s3 + d) * inv2);
                    uint8_t x11 = (uint8_t)modp((-s3 - d) * inv2);
                    if (!((r4_mask >> x21) & 1ULL)) continue;
                    if (!((adj_x22 >> x11) & 1ULL)) continue;

                    g[1] = x01; g[11] = x11; g[21] = x21;
                    uint32_t r2_cnt;
                    const Rem3* r2_ptr = get_pair_begin(x11, g[12], r2_cnt);
                    if (!r2_cnt) continue;

                    for (uint32_t ir4 = 0; ir4 < r4_cnt; ++ir4) {
                        const Rem3& r4 = r4_ptr[ir4];
                        uint8_t rem4[2];
                        if (r4.a == x21) { rem4[0] = r4.b; rem4[1] = r4.c; }
                        else if (r4.b == x21) { rem4[0] = r4.a; rem4[1] = r4.c; }
                        else if (r4.c == x21) { rem4[0] = r4.a; rem4[1] = r4.b; }
                        else continue;

                        bool r4_01 = ((adj_x22 >> rem4[0]) & 1ULL) && ((c3_mask >> rem4[1]) & 1ULL);
                        bool r4_10 = (rem4[0] != rem4[1]) && ((adj_x22 >> rem4[1]) & 1ULL) && ((c3_mask >> rem4[0]) & 1ULL);
                        if (!r4_01 && !r4_10) continue;

                        for (int sw0 = 0; sw0 < 2; ++sw0) {
                            if (sw0 ? !ba_ok : !ab_ok) continue;
                            g[2] = sw0 ? vb : va;
                            g[3] = sw0 ? va : vb;

                            uint32_t c2_cnt;
                            const Rem3* c2_ptr = get_pair_begin(g[2], g[12], c2_cnt);
                            if (!c2_cnt) continue;

                            for (int sw4 = 0; sw4 < 2; ++sw4) {
                                if (sw4 ? !r4_10 : !r4_01) continue;
                                g[22] = sw4 ? rem4[1] : rem4[0];
                                g[23] = sw4 ? rem4[0] : rem4[1];

                                uint8_t x13 = (uint8_t)modp(-(g[3] + g[8] + g[18] + g[23]));
                                if ((g[3]*g[3] + g[8]*g[8] + x13*x13 + g[18]*g[18] + g[23]*g[23]) % p != S2) continue;
                                g[13] = x13;

                                for (uint32_t ic2 = 0; ic2 < c2_cnt; ++ic2) {
                                    const Rem3& c2 = c2_ptr[ic2];
                                    uint8_t rc2[2];
                                    if (c2.a == g[22]) { rc2[0] = c2.b; rc2[1] = c2.c; }
                                    else if (c2.b == g[22]) { rc2[0] = c2.a; rc2[1] = c2.c; }
                                    else if (c2.c == g[22]) { rc2[0] = c2.a; rc2[1] = c2.b; }
                                    else continue;

                                    int n_c2 = (rc2[0] == rc2[1]) ? 1 : 2;
                                    for (int sc2 = 0; sc2 < n_c2; ++sc2) {
                                        uint8_t x7 = rc2[sc2], x17 = rc2[1 - sc2];
                                        if (!((r1_mask >> x7) & 1ULL) || !((r3_mask >> x17) & 1ULL)) continue;
                                        g[7] = x7; g[17] = x17;

                                        for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                                            const Rem3& r2 = r2_ptr[ir2];
                                            uint8_t rr2[2];
                                            if (r2.a == x13) { rr2[0] = r2.b; rr2[1] = r2.c; }
                                            else if (r2.b == x13) { rr2[0] = r2.a; rr2[1] = r2.c; }
                                            else if (r2.c == x13) { rr2[0] = r2.a; rr2[1] = r2.b; }
                                            else continue;

                                            int n_r2 = (rr2[0] == rr2[1]) ? 1 : 2;
                                            for (int sr2 = 0; sr2 < n_r2; ++sr2) {
                                                uint8_t x10 = rr2[sr2], x14 = rr2[1 - sr2];
                                                if (!((c0_mask >> x10) & 1ULL)) continue;
                                                g[10] = x10; g[14] = x14;

                                                for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                                                    const Rem3& c0 = c0_ptr[ic0];
                                                    uint8_t rc0[2];
                                                    if (c0.a == x10) { rc0[0] = c0.b; rc0[1] = c0.c; }
                                                    else if (c0.b == x10) { rc0[0] = c0.a; rc0[1] = c0.c; }
                                                    else if (c0.c == x10) { rc0[0] = c0.a; rc0[1] = c0.b; }
                                                    else continue;

                                                    int n_c0 = (rc0[0] == rc0[1]) ? 1 : 2;
                                                    for (int sc0 = 0; sc0 < n_c0; ++sc0) {
                                                        uint8_t x5 = rc0[sc0], x15 = rc0[1 - sc0];
                                                        if (!((r1_mask >> x5) & 1ULL) || !((r3_mask >> x15) & 1ULL)) continue;

                                                        uint8_t x9  = (uint8_t)modp(-(x5 + g[6] + x7 + g[8]));
                                                        if ((x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9) % p != S2) continue;

                                                        uint8_t x19 = (uint8_t)modp(-(x15 + g[16] + x17 + g[18]));
                                                        if ((x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19) % p != S2) continue;

                                                        if ((g[4] + x9 + x14 + x19 + g[24]) % p != 0) continue;
                                                        if ((g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24]) % p != S2) continue;

                                                        g[5] = x5; g[15] = x15;
                                                        g[9] = x9; g[19] = x19;
                                                        record_sol(g);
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

    void solve_exact() {
        for (int x12 = 0; x12 < p; ++x12) {
            for (int x00 = 0; x00 < p; ++x00) {
                for (int x06 = 0; x06 < p; ++x06) {
                    int s3_d0 = (x12 + x00 + x06) % p;
                    int q3_d0 = (x12 * x12 + x00 * x00 + x06 * x06) % p;
                    int disc0 = modp(2 * (S2 - q3_d0) - s3_d0 * s3_d0);
                    int nr0 = n_roots[disc0];
                    if (nr0 == 0) continue;
                    for (int x04 = 0; x04 < p; ++x04) {
                        for (int x08 = 0; x08 < p; ++x08) {
                            int s3_d1 = (x12 + x04 + x08) % p;
                            int q3_d1 = (x12 * x12 + x04 * x04 + x08 * x08) % p;
                            int disc1 = modp(2 * (S2 - q3_d1) - s3_d1 * s3_d1);
                            int nr1 = n_roots[disc1];
                            if (nr1 == 0) continue;

                            uint8_t g[25]{};
                            g[12] = (uint8_t)x12; g[0] = (uint8_t)x00; g[6] = (uint8_t)x06;
                            g[4]  = (uint8_t)x04; g[8] = (uint8_t)x08;
                            for (int i0 = 0; i0 < nr0; ++i0) {
                                int d0 = sq_roots[disc0][i0];
                                g[18] = (uint8_t)modp((-s3_d0 - d0) * inv2);
                                g[24] = (uint8_t)modp((-s3_d0 + d0) * inv2);
                                for (int i1 = 0; i1 < nr1; ++i1) {
                                    int d1 = sq_roots[disc1][i1];
                                    g[16] = (uint8_t)modp((-s3_d1 - d1) * inv2);
                                    g[20] = (uint8_t)modp((-s3_d1 + d1) * inv2);
                                    complete_x_skeleton(g);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

static int find_non_qr(int p) {
    for (int g = 2; g < p; ++g) {
        bool is_qr = false;
        for (int r = 0; r < p; ++r) {
            if ((r * r) % p == g) { is_qr = true; break; }
        }
        if (!is_qr) return g;
    }
    return 1;
}

static void decode_p4_index(uint32_t idx, int p, int b[5]) {
    uint32_t lead_off[5];
    lead_off[4] = 0;
    lead_off[3] = 1;
    lead_off[2] = 1 + (uint32_t)p;
    lead_off[1] = 1 + (uint32_t)p + (uint32_t)p * p;
    lead_off[0] = 1 + (uint32_t)p + (uint32_t)p * p + (uint32_t)p * p * p;
    int lead = 0;
    for (int l = 4; l >= 0; --l) {
        if (idx >= lead_off[l]) lead = l;
        else break;
    }
    // Wait: lead_off increases as l decreases!
    lead = 4;
    for (int l = 0; l < 5; ++l) {
        if (idx >= lead_off[l]) { lead = l; break; }
    }
    uint32_t rem = idx - lead_off[lead];
    for (int i = 0; i < lead; ++i) b[i] = 0;
    b[lead] = 1;
    for (int i = 4; i > lead; --i) {
        b[i] = (int)(rem % (uint32_t)p);
        rem /= (uint32_t)p;
    }
}

// Compute rank of monomial evaluation matrix of degree `deg` over F_p on point list `pts`
static int test_degree_equations(const std::vector<std::array<int, 5>>& pts, int deg, int p, std::vector<int>& inv_table) {
    // Generate all degree-`deg` exponent 5-tuples
    std::vector<std::array<int, 5>> exps;
    for (int e0 = 0; e0 <= deg; ++e0)
        for (int e1 = 0; e1 <= deg - e0; ++e1)
            for (int e2 = 0; e2 <= deg - e0 - e1; ++e2)
                for (int e3 = 0; e3 <= deg - e0 - e1 - e2; ++e3) {
                    int e4 = deg - e0 - e1 - e2 - e3;
                    exps.push_back({e0, e1, e2, e3, e4});
                }
    int ncols = (int)exps.size();
    std::vector<std::vector<int>> basis(ncols);
    std::vector<bool> has_piv(ncols, false);
    int rk = 0;

    for (const auto& pt : pts) {
        int pows[5][16];
        for (int v = 0; v < 5; ++v) {
            pows[v][0] = 1;
            for (int e = 1; e <= deg; ++e) pows[v][e] = (pows[v][e - 1] * pt[v]) % p;
        }
        std::vector<int> row(ncols);
        for (int c = 0; c < ncols; ++c) {
            int val = pows[0][exps[c][0]];
            val = (val * pows[1][exps[c][1]]) % p;
            val = (val * pows[2][exps[c][2]]) % p;
            val = (val * pows[3][exps[c][3]]) % p;
            val = (val * pows[4][exps[c][4]]) % p;
            row[c] = val;
        }
        for (int c = 0; c < ncols; ++c) {
            if (row[c] == 0) continue;
            if (!has_piv[c]) {
                int iv = inv_table[row[c]];
                for (int j = c; j < ncols; ++j) row[j] = (row[j] * iv) % p;
                basis[c] = std::move(row);
                has_piv[c] = true;
                ++rk;
                if (rk == ncols) return ncols;
                break;
            } else {
                int f = row[c];
                const auto& brow = basis[c];
                for (int j = c; j < ncols; ++j) {
                    int v = row[j] - f * brow[j];
                    v %= p; if (v < 0) v += p;
                    row[j] = v;
                }
            }
        }
    }
    return rk;
}

static bool is_on_L1_L2(const std::array<int, 5>& b, int p) {
    if (b[4] != 0) return false;
    if ((b[0] + b[2]) % p == 0 && (b[1] - b[3] + p) % p == 0) return true;
    if ((b[0] + b[1]) % p == 0 && (b[2] + b[3]) % p == 0) return true;
    return false;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <p>\n";
        return 2;
    }
    int p = std::atoi(argv[1]);
    int nqr = find_non_qr(p);
    int s2_classes[3] = {0, 1, nqr};
    uint32_t p4_size = 1 + (uint32_t)p + (uint32_t)p*p + (uint32_t)p*p*p + (uint32_t)p*p*p*p;

    std::vector<uint32_t> hit_ge16(p4_size, 0);
    std::vector<uint32_t> hit_maxdist(p4_size, 0);
    std::vector<uint32_t> hit_all_nzB(p4_size, 0);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_raw_sols = 0, total_ge16 = 0, total_ge16_B0 = 0;

    for (int ci = 0; ci < 3; ++ci) {
        int s2 = s2_classes[ci];
        ProjFpSolver solver(p, s2, hit_ge16, hit_maxdist, hit_all_nzB);
        solver.solve_exact();
        total_raw_sols += solver.sols_found;
        total_ge16 += solver.sols_ge16;
        total_ge16_B0 += solver.sols_ge16_B0;
        std::cout << "  S2=" << s2 << ": sols=" << solver.sols_found
                  << " ge16=" << solver.sols_ge16 << " ge16_B0=" << solver.sols_ge16_B0 << std::endl;
    }

    std::vector<std::array<int, 5>> pts_ge16;
    std::vector<std::array<int, 5>> pts_all_nzB;
    uint32_t cnt_all_nzB = 0;
    uint32_t cnt_ge16_on_L12 = 0;
    uint32_t cnt_all_on_L12 = 0;
    uint32_t dist_ge_counts[26]{};
    uint32_t max_mult = 0;
    std::array<int, 5> top_B{};

    for (uint32_t idx = 0; idx < p4_size; ++idx) {
        if (hit_all_nzB[idx] > 0) {
            ++cnt_all_nzB;
            int b[5];
            decode_p4_index(idx, p, b);
            std::array<int, 5> arr = {b[0], b[1], b[2], b[3], b[4]};
            pts_all_nzB.push_back(arr);
            if (is_on_L1_L2(arr, p)) ++cnt_all_on_L12;
        }
        if (hit_maxdist[idx] >= 16) {
            for (uint32_t d = 16; d <= hit_maxdist[idx] && d <= 25; ++d) dist_ge_counts[d]++;
        }
        if (hit_ge16[idx] > 0) {
            int b[5];
            decode_p4_index(idx, p, b);
            std::array<int, 5> arr = {b[0], b[1], b[2], b[3], b[4]};
            pts_ge16.push_back(arr);
            if (is_on_L1_L2(arr, p)) ++cnt_ge16_on_L12;
            if (hit_ge16[idx] > max_mult) {
                max_mult = hit_ge16[idx];
                top_B = arr;
            }
        }
    }

    std::vector<int> inv_table(p, 0);
    inv_table[1] = 1;
    for (int i = 2; i < p; ++i) inv_table[i] = (p - (p / i) * inv_table[p % i] % p) % p;

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "P4_PROJECTION p=" << p << " time=" << dt << "s\n";
    std::cout << "  |P^4(F_p)| = " << p4_size << "\n";
    std::cout << "  |H_all_nzB(F_p)| = " << cnt_all_nzB << " (" << 100.0 * cnt_all_nzB / p4_size << "%), on_L1_L2=" << cnt_all_on_L12 << "\n";
    std::cout << "  |H_ge16(F_p)| = " << pts_ge16.size() << " (" << 100.0 * pts_ge16.size() / p4_size << "%), on_L1_L2=" << cnt_ge16_on_L12 << "\n";
    for (int d = 16; d <= 25; ++d) {
        if (dist_ge_counts[d] > 0) {
            std::cout << "  |H_ge" << d << "(F_p)| = " << dist_ge_counts[d]
                      << " (" << 100.0 * dist_ge_counts[d] / p4_size << "%)\n";
        }
    }
    std::cout << "  top_B_ge16 = [" << top_B[0] << "," << top_B[1] << "," << top_B[2] << "," << top_B[3] << "," << top_B[4] << "] raw_count=" << max_mult << "\n";

    // Test low-degree defining equations on H_ge16(F_p) and H_all_nzB(F_p)
    int mon_counts[11] = {0, 5, 15, 35, 70, 126, 210, 330, 495, 715, 1001};
    for (int deg = 1; deg <= 10; ++deg) {
        int rk16 = test_degree_equations(pts_ge16, deg, p, inv_table);
        int rkall = test_degree_equations(pts_all_nzB, deg, p, inv_table);
        std::cout << "  deg=" << deg << " (mons=" << mon_counts[deg] << "): H_ge16 rank=" << rk16
                  << " (null=" << (mon_counts[deg] - rk16) << "), H_all_nzB rank=" << rkall
                  << " (null=" << (mon_counts[deg] - rkall) << ")\n";
    }
    return 0;
}
