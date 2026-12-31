#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <unordered_set>
#include <vector>

using namespace std;
using i64 = long long;
using u64 = uint64_t;

static bool hasse_norm_ok(int k) {
    int n = k;
    for (int d = 2; d * d <= n; ++d) {
        if (n % d == 0) {
            int cnt = 0;
            while (n % d == 0) { n /= d; ++cnt; }
            if ((cnt & 1) && d != 5 && (d % 5 == 2 || d % 5 == 3)) return false;
        }
    }
    if (n > 1 && n != 5 && (n % 5 == 2 || n % 5 == 3)) return false;
    return true;
}

static bool is_squarefree(int m) {
    for (int d = 2; d * d <= m; ++d) {
        if (m % (d * d) == 0) return false;
    }
    return true;
}

static inline i64 isqrt64(i64 x) {
    if (x < 0) return -1;
    i64 r = (i64)std::sqrt((double)x);
    while ((r + 1) * (r + 1) <= x) ++r;
    while (r * r > x) --r;
    return (r * r == x) ? r : -1;
}

struct Row5 {
    int v[5];
    array<int, 5> sorted_canon;
};

static array<int, 5> make_canon_row(const int v[5]) {
    array<int, 5> s = {v[0], v[1], v[2], v[3], v[4]};
    sort(s.begin(), s.end(), greater<int>());
    array<int, 5> neg = {-s[4], -s[3], -s[2], -s[1], -s[0]};
    return min(s, neg);
}

static bool has_5_distinct(const int v[5]) {
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (v[i] == v[j]) return false;
    return true;
}

static int count_distinct_5x5(const int X[5][5]) {
    int a[25];
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) a[i * 5 + j] = X[i][j];
    sort(a, a + 25);
    int cnt = 1;
    for (int i = 1; i < 25; ++i) if (a[i] != a[i - 1]) ++cnt;
    return cnt;
}

static double det4_on_1perp(const int X[5][5]) {
    // Basis of 1^perp: w1=(1,1,-1,-1,0), w2=(1,-1,1,-1,0), w3=(1,-1,-1,1,0), w4=(1,1,1,1,-4)
    static const double W[4][5] = {
        {0.5, 0.5, -0.5, -0.5, 0.0},
        {0.5, -0.5, 0.5, -0.5, 0.0},
        {0.5, -0.5, -0.5, 0.5, 0.0},
        {1.0 / sqrt(20.0), 1.0 / sqrt(20.0), 1.0 / sqrt(20.0), 1.0 / sqrt(20.0), -4.0 / sqrt(20.0)}
    };
    double M[4][4] = {};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double s = 0.0;
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 5; ++c)
                    s += W[i][r] * X[r][c] * W[j][c];
            M[i][j] = s;
        }
    }
    // 4x4 Gaussian elimination det
    double det = 1.0;
    for (int c = 0; c < 4; ++c) {
        int piv = c;
        for (int r = c + 1; r < 4; ++r) if (fabs(M[r][c]) > fabs(M[piv][c])) piv = r;
        if (piv != c) { for (int j = c; j < 4; ++j) swap(M[c][j], M[piv][j]); det = -det; }
        det *= M[c][c];
        if (fabs(M[c][c]) < 1e-12) return 0.0;
        for (int r = c + 1; r < 4; ++r) {
            double f = M[r][c] / M[c][c];
            for (int j = c; j < 4; ++j) M[r][j] -= f * M[c][j];
        }
    }
    return det;
}

// Precompute all 120 transversals & all 900 ordered (2,2,1) 1-intersecting pairs & (4,1) pairs
struct TransTables {
    array<array<int, 5>, 120> perm;
    vector<pair<int, int>> pairs_221;
    vector<pair<int, int>> pairs_41;
};

static TransTables build_trans_tables() {
    TransTables tt;
    array<int, 5> p = {0, 1, 2, 3, 4};
    int idx = 0;
    do {
        tt.perm[idx++] = p;
    } while (next_permutation(p.begin(), p.end()));

    for (int i = 0; i < 120; ++i) {
        for (int j = i + 1; j < 120; ++j) {
            int eq = 0;
            for (int r = 0; r < 5; ++r) if (tt.perm[i][r] == tt.perm[j][r]) ++eq;
            if (eq != 1) continue;
            // Cycle type of perm[j]^{-1} o perm[i]
            int inv_j[5];
            for (int r = 0; r < 5; ++r) inv_j[tt.perm[j][r]] = r;
            int q[5];
            for (int r = 0; r < 5; ++r) q[r] = inv_j[tt.perm[i][r]];
            bool is_221 = true;
            for (int r = 0; r < 5; ++r) if (q[q[r]] != r) { is_221 = false; break; }
            if (is_221) tt.pairs_221.push_back({i, j});
            else tt.pairs_41.push_back({i, j});
        }
    }
    return tt;
}

// Generate all zero-sum 5-tuples x with sum(x^2) == 4k and r0 . x == -k
// Uses exact 1D quadratic reduction for (x1, x2, x3) given (x0, x4).
static void find_cands_for_r0(const int r0[5], int k, bool d25_only, vector<Row5>& out) {
    out.clear();
    int s2 = 4 * k;
    int a0 = r0[0], a1 = r0[1], a2 = r0[2], a3 = r0[3], a4 = r0[4];
    int M = (int)std::sqrt((double)s2);
    // In d25_only mode, r0 is strictly decreasing: a0 > a1 > a2 > a3 > a4, so a1 != a3 and a2 != a3.
    // Even if ties exist (in --all mode), pick two indices among {1,2,3} with distinct a's, or handle all equal.
    int i1 = 1, i2 = 2, i3 = 3;
    if (a2 == a3 && a1 != a3) { /* still ok: q = a2 - a3 == 0 handled below */ }

    int p = a1 - a3;
    int q = a2 - a3;

    // 4 x_0^2 + ... <= 16 k / 5? Actually max |x_i| <= sqrt(4/5 * 4k) = sqrt(3.2 * k)
    int xmax = (int)std::sqrt(3.2 * k) + 1;
    if (xmax > M) xmax = M;

    for (int x0 = -xmax; x0 <= xmax; ++x0) {
        if (d25_only && (x0 == a0 || x0 == a1 || x0 == a2 || x0 == a3 || x0 == a4)) continue;
        // 4 x4^2 + 2 x0 x4 + 4 x0^2 - 12 k <= 0
        double disc_x4 = 4.0 * x0 * x0 - 16.0 * (4.0 * x0 * x0 - 12.0 * k);
        if (disc_x4 < 0) continue;
        double sd = sqrt(disc_x4);
        int x4_lo = max(-xmax, (int)ceil((-2.0 * x0 - sd) / 8.0) - 1);
        int x4_hi = min(xmax, (int)floor((-2.0 * x0 + sd) / 8.0) + 1);
        for (int x4 = x4_lo; x4 <= x4_hi; ++x4) {
            if (d25_only && (x4 == x0 || x4 == a0 || x4 == a1 || x4 == a2 || x4 == a3 || x4 == a4)) continue;
            i64 S = -(i64)x0 - x4;
            i64 Q = (i64)s2 - (i64)x0 * x0 - (i64)x4 * x4;
            if (3 * Q < S * S) continue;
            i64 D = -(i64)k - (i64)a0 * x0 - (i64)a4 * x4;
            i64 E = D - (i64)a3 * S;

            auto push_sol = [&](int x1, int x2, int x3) {
                if (x1 * x1 + x2 * x2 + x3 * x3 != Q) return;
                if (x1 + x2 + x3 != S) return;
                if (a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3 + a4 * x4 != -k) return;
                int v[5] = {x0, x1, x2, x3, x4};
                if (d25_only) {
                    if (!has_5_distinct(v)) return;
                    for (int t = 0; t < 5; ++t)
                        for (int u = 0; u < 5; ++u)
                            if (v[t] == r0[u]) return;
                }
                Row5 rw;
                for (int t = 0; t < 5; ++t) rw.v[t] = v[t];
                rw.sorted_canon = make_canon_row(v);
                out.push_back(rw);
            };

            if (p == 0 && q == 0) {
                if (E != 0) continue;
                // a1 == a2 == a3: solve x1 + x2 + x3 = S, x1^2 + x2^2 + x3^2 = Q
                int b1 = (int)floor(S / 3.0 - sqrt(max(0.0, 2.0 * (3 * Q - S * S) / 9.0))) - 1;
                int b2 = (int)ceil(S / 3.0 + sqrt(max(0.0, 2.0 * (3 * Q - S * S) / 9.0))) + 1;
                for (int x1 = b1; x1 <= b2; ++x1) {
                    i64 s23 = S - x1;
                    i64 q23 = Q - (i64)x1 * x1;
                    i64 d23 = 2 * q23 - s23 * s23;
                    i64 r23 = isqrt64(d23);
                    if (r23 < 0) continue;
                    if (((s23 + r23) & 1) == 0) {
                        int x2 = (int)((s23 + r23) / 2);
                        int x3 = (int)(s23 - x2);
                        push_sol(x1, x2, x3);
                        if (r23 != 0) push_sol(x1, x3, x2);
                    }
                }
            } else if (q == 0) {
                // p * x1 = E
                if (E % p != 0) continue;
                int x1 = (int)(E / p);
                i64 s23 = S - x1;
                i64 q23 = Q - (i64)x1 * x1;
                i64 d23 = 2 * q23 - s23 * s23;
                i64 r23 = isqrt64(d23);
                if (r23 < 0) continue;
                if (((s23 + r23) & 1) == 0) {
                    int x2 = (int)((s23 + r23) / 2);
                    int x3 = (int)(s23 - x2);
                    push_sol(x1, x2, x3);
                    if (r23 != 0) push_sol(x1, x3, x2);
                }
            } else {
                // A x1^2 + 2 B_h x1 + C = 0
                i64 A = 2LL * ((i64)p * p - (i64)p * q + (i64)q * q);
                i64 Bh = (i64)(p - q) * q * S - (i64)(2 * p - q) * E;
                i64 C = E * E + (q * S - E) * (q * S - E) - (i64)q * q * Q;
                i64 disc = Bh * Bh - A * C;
                i64 sd1 = isqrt64(disc);
                if (sd1 < 0) continue;
                for (int sg : {1, -1}) {
                    if (sg == -1 && sd1 == 0) continue;
                    i64 num1 = -Bh + sg * sd1;
                    if (num1 % A != 0) continue;
                    int x1 = (int)(num1 / A);
                    i64 num2 = E - (i64)p * x1;
                    if (num2 % q != 0) continue;
                    int x2 = (int)(num2 / q);
                    int x3 = (int)(S - x1 - x2);
                    push_sol(x1, x2, x3);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    int k_max = 1000;
    int k_min = 1;
    bool d25_only = true;
    bool m_mult5_only = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--kmin" && i + 1 < argc) k_min = stoi(argv[++i]);
        else if (arg == "--kmax" && i + 1 < argc) k_max = stoi(argv[++i]);
        else if (arg == "--all") d25_only = false;
        else if (arg == "--m5") m_mult5_only = true;
    }

    auto tt = build_trans_tables();
    auto t0 = chrono::steady_clock::now();

    i64 total_k_tested = 0;
    i64 total_semi_orbits = 0;
    i64 total_pos_tr0_ns = 0;
    i64 total_neg_tr0_ns = 0;
    i64 hits_24 = 0;
    i64 hits_23 = 0;
    i64 hits_22 = 0;
    double best_rel_gap = 1e18;
    int best_s2 = 0;
    int best_gap = 1e9;
    int best_X[5][5] = {};

    vector<Row5> cands;
    for (int k = k_min; k <= k_max; ++k) {
        if (m_mult5_only && (k % 5 != 0 || !is_squarefree(k / 5))) continue;
        if (!hasse_norm_ok(k)) continue;
        total_k_tested++;
        int s2 = 4 * k;

        // Enumerate canonical r0 (sorted descending, r0[0] >= -r0[4], etc.)
        int M = (int)std::sqrt((double)s2);
        int xmax = (int)std::sqrt(3.2 * k) + 1;
        if (xmax > M) xmax = M;

        vector<array<int, 5>> r0_list;
        for (int a0 = 1; a0 <= xmax; ++a0) {
            for (int a1 = d25_only ? a0 - 1 : a0; a1 >= -xmax; --a1) {
                for (int a2 = d25_only ? a1 - 1 : a1; a2 >= -xmax; --a2) {
                    int rem_sq = s2 - a0 * a0 - a1 * a1 - a2 * a2;
                    int s34 = -(a0 + a1 + a2);
                    i64 disc34 = 2LL * rem_sq - (i64)s34 * s34;
                    i64 r34 = isqrt64(disc34);
                    if (r34 < 0 || ((s34 + r34) & 1)) continue;
                    int a3 = (int)((s34 + r34) / 2);
                    int a4 = s34 - a3;
                    if (d25_only) {
                        if (!(a2 > a3 && a3 > a4)) continue;
                    } else {
                        if (!(a2 >= a3 && a3 >= a4)) continue;
                    }
                    array<int, 5> arr = {a0, a1, a2, a3, a4};
                    array<int, 5> neg = {-a4, -a3, -a2, -a1, -a0};
                    if (neg < arr) continue;
                    r0_list.push_back(arr);
                }
            }
        }

        // Track unique canonical orbits per k to avoid duplicate counting
        set<array<int, 25>> seen_k;
        i64 k_semi = 0;

        for (const auto& r0_arr : r0_list) {
            find_cands_for_r0(r0_arr.data(), k, d25_only, cands);
            int nc = (int)cands.size();
            if (nc < 3) continue;

            // Prune cands with sorted_canon < r0_arr (since r0_arr is minimal in its orbit!)
            vector<Row5> fcands;
            fcands.reserve(nc);
            for (auto& cw : cands) {
                if (cw.sorted_canon < r0_arr) continue;
                fcands.push_back(cw);
            }
            nc = (int)fcands.size();
            if (nc < 3) continue;

            // Build bitset adjacency matrix (words of 64 bits)
            int nwords = (nc + 63) / 64;
            vector<u64> adj((size_t)nc * nwords, 0ULL);
            for (int i = 0; i < nc; ++i) {
                for (int j = i + 1; j < nc; ++j) {
                    int dot = 0;
                    for (int c = 0; c < 5; ++c) dot += fcands[i].v[c] * fcands[j].v[c];
                    if (dot != -k) continue;
                    if (d25_only) {
                        bool clash = false;
                        for (int a = 0; a < 5 && !clash; ++a)
                            for (int b = 0; b < 5; ++b)
                                if (fcands[i].v[a] == fcands[j].v[b]) { clash = true; break; }
                        if (clash) continue;
                    }
                    adj[(size_t)i * nwords + (j >> 6)] |= (1ULL << (j & 63));
                }
            }

            // Find all triangles (i < j < l) in fcands
            for (int i = 0; i < nc; ++i) {
                const u64* ai = &adj[(size_t)i * nwords];
                for (int j = i + 1; j < nc; ++j) {
                    if (!((ai[j >> 6] >> (j & 63)) & 1ULL)) continue;
                    const u64* aj = &adj[(size_t)j * nwords];
                    for (int w = (j >> 6); w < nwords; ++w) {
                        u64 common = ai[w] & aj[w];
                        if (w == (j >> 6)) {
                            int sh = (j & 63) + 1;
                            common = (sh >= 64) ? 0ULL : (ai[w] & aj[w] & (~0ULL << sh));
                        }
                        while (common) {
                            int b = __builtin_ctzll(common);
                            common &= common - 1;
                            int l = (w << 6) + b;

                            int r4[5];
                            for (int c = 0; c < 5; ++c) {
                                r4[c] = -(r0_arr[c] + fcands[i].v[c] + fcands[j].v[c] + fcands[l].v[c]);
                            }
                            if (make_canon_row(r4) < r0_arr) continue;
                            if (d25_only) {
                                if (!has_5_distinct(r4)) continue;
                                bool clash = false;
                                for (int c = 0; c < 5 && !clash; ++c) {
                                    for (int u = 0; u < 5; ++u) {
                                        if (r4[c] == r0_arr[u] || r4[c] == fcands[i].v[u] ||
                                            r4[c] == fcands[j].v[u] || r4[c] == fcands[l].v[u]) {
                                            clash = true; break;
                                        }
                                    }
                                }
                                if (clash) continue;
                            }

                            int X[5][5];
                            for (int c = 0; c < 5; ++c) {
                                X[0][c] = r0_arr[c];
                                X[1][c] = fcands[i].v[c];
                                X[2][c] = fcands[j].v[c];
                                X[3][c] = fcands[l].v[c];
                                X[4][c] = r4[c];
                            }

                            // Verify exact row/col sums and X X^T
                            // Also check all 120 transversals!
                            int t_s1[120], t_s2[120];
                            for (int tid = 0; tid < 120; ++tid) {
                                int s1t = 0, s2t = 0;
                                for (int r = 0; r < 5; ++r) {
                                    int val = X[r][tt.perm[tid][r]];
                                    s1t += val;
                                    s2t += val * val;
                                }
                                t_s1[tid] = s1t;
                                t_s2[tid] = s2t;
                            }

                            // Canonicalize X up to row ordering for dedup?
                            // Quick canonical key: sort rows lexicographically (already sorted r1<r2<r3? No, just sort 5 rows)
                            array<int, 25> key;
                            array<array<int, 5>, 5> rows_s;
                            for (int r = 0; r < 5; ++r)
                                for (int c = 0; c < 5; ++c) rows_s[r][c] = X[r][c];
                            sort(rows_s.begin(), rows_s.end());
                            for (int r = 0; r < 5; ++r)
                                for (int c = 0; c < 5; ++c) key[r * 5 + c] = rows_s[r][c];
                            if (!seen_k.insert(key).second) continue;

                            k_semi++;
                            total_semi_orbits++;

                            // Check det > 0 vs det < 0 on all (2,2,1) transversal pairs with Tr=0
                            double det_base = det4_on_1perp(X);
                            for (const auto& pr : tt.pairs_221) {
                                int p1 = pr.first, p2 = pr.second;
                                int s1_ok = (t_s1[p1] == 0) + (t_s1[p2] == 0);
                                int s2_ok = (t_s2[p1] == s2) + (t_s2[p2] == s2);
                                int extra = s1_ok + s2_ok;

                                if (s1_ok == 2) {
                                    // Check if symmetric under permuting p1 -> D0, p2 -> D1?
                                    // Build permuted matrix Xp where p1 is D0 and p2 is D1 (just check det sign and sym)
                                    // Wait: in --all mode, check Tr=0 on p1 alone!
                                }
                                if (extra == 4) {
                                    hits_24++;
                                    cout << "HIT_24_24 k=" << k << " S2=" << s2 << " p1=" << p1 << " p2=" << p2 << "\n";
                                    for (int r = 0; r < 5; ++r) {
                                        for (int c = 0; c < 5; ++c) cout << X[r][c] << (c < 4 ? " " : "\n");
                                    }
                                    cout.flush();
                                } else if (extra == 3) {
                                    hits_23++;
                                    cout << "HIT_23_24 k=" << k << " S2=" << s2 << " p1=" << p1 << " p2=" << p2 << "\n";
                                    for (int r = 0; r < 5; ++r) {
                                        for (int c = 0; c < 5; ++c) cout << X[r][c] << (c < 4 ? " " : "\n");
                                    }
                                    cout.flush();
                                } else if (s1_ok == 2 && d25_only) {
                                    hits_22++;
                                    int gap = abs(t_s2[p1] - s2) + abs(t_s2[p2] - s2);
                                    double rel = (double)gap / (double)s2;
                                    if (rel < best_rel_gap) {
                                        best_rel_gap = rel;
                                        best_s2 = s2;
                                        best_gap = gap;
                                        // Permute cols so p1 -> D0! Wait: let's store permuted X where p1 is main diag and p2 is anti-diag!
                                        // Find row_map, col_map sending p1 -> D0 and p2 -> D1:
                                        int inv_p2[5];
                                        for (int r = 0; r < 5; ++r) inv_p2[tt.perm[p2][r]] = r;
                                        int q[5];
                                        for (int r = 0; r < 5; ++r) q[r] = inv_p2[tt.perm[p1][r]];
                                        // q has cycle type (2,2,1): 1 fixed point -> row 2, two 2-cycles -> (0,4) and (1,3)
                                        int rmap[5];
                                        int pairs_found = 0;
                                        bool used[5] = {};
                                        for (int r = 0; r < 5; ++r) {
                                            if (used[r]) continue;
                                            if (q[r] == r) { rmap[2] = r; used[r] = true; }
                                            else {
                                                int a = r, b = q[r];
                                                used[a] = used[b] = true;
                                                if (pairs_found == 0) { rmap[0] = a; rmap[4] = b; }
                                                else { rmap[1] = a; rmap[3] = b; }
                                                pairs_found++;
                                            }
                                        }
                                        for (int r = 0; r < 5; ++r)
                                            for (int c = 0; c < 5; ++c)
                                                best_X[r][c] = X[rmap[r]][tt.perm[p1][rmap[c]]];
                                    }
                                }
                            }
                            if (!d25_only) {
                                // Check all 120 transversals for Tr(P X) == 0 and non-symmetry of P X!
                                for (int tid = 0; tid < 120; ++tid) {
                                    if (t_s1[tid] != 0) continue;
                                    int Xp[5][5];
                                    for (int r = 0; r < 5; ++r)
                                        for (int c = 0; c < 5; ++c)
                                            Xp[r][c] = X[r][tt.perm[tid][c]];
                                    bool sym = true;
                                    for (int r = 0; r < 5 && sym; ++r)
                                        for (int c = r + 1; c < 5; ++c)
                                            if (Xp[r][c] != Xp[c][r]) { sym = false; break; }
                                    if (sym) continue;
                                    double d = det4_on_1perp(Xp);
                                    if (d > 0) total_pos_tr0_ns++;
                                    else total_neg_tr0_ns++;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!d25_only && k_semi > 0) {
            cout << "ALL k=" << k << " S2=" << s2 << " semi_orbits=" << k_semi
                 << " pos_tr0_ns=" << total_pos_tr0_ns << " neg_tr0_ns=" << total_neg_tr0_ns << "\n";
        } else if (d25_only && k_semi > 0) {
            cout << "D25 k=" << k << " S2=" << s2 << " semi_orbits=" << k_semi << "\n";
        }
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "DONE k=[" << k_min << "," << k_max << "] d25_only=" << d25_only
         << " k_tested=" << total_k_tested << " semi_orbits=" << total_semi_orbits
         << " pos_tr0_ns=" << total_pos_tr0_ns << " neg_tr0_ns=" << total_neg_tr0_ns
         << " hits_24=" << hits_24 << " hits_23=" << hits_23 << " hits_22=" << hits_22
         << " best_rel_gap=" << best_rel_gap << " best_S2=" << best_s2 << " best_gap=" << best_gap
         << " sec=" << sec << "\n";
    if (best_s2 > 0) {
        cout << "BEST_22_GRID\n";
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 5; ++c) cout << best_X[r][c] << (c < 4 ? " " : "\n");
    }
    return 0;
}
