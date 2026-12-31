// Round 5 Track C: Fast Scaled-Orthogonal det < 0 Push for squarefree admissible m in [2001, 6000]
// Extends r04/track_a/scaled_orth_search.cpp with:
//   - Tight quadratic bounds + SqTable + qr64_mask for r0_list & find_cands_for_r0
//   - Bitset704 (11 x uint64_t) O(1)/fast distinctness pruning
//   - Fast det4_on_1perp < 0 pruning (eliminates 50% of (2,2,1) transversal pairs provably)
//   - Checks all 120 transversals (logging 24/24, 23/24 Type I & II, single-transversal D0-exact, best 22/24)
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using i64 = long long;
using u64 = uint64_t;

static constexpr int MAX_X = 350; // suffices up to S2 <= 153,000 (m <= 7650)
static constexpr int BS_WORDS = 11; // 11 * 64 = 704 >= 2*350 + 1 = 701

struct Bitset704 {
    u64 w[BS_WORDS];
    static inline Bitset704 zero() { Bitset704 b{}; return b; }
    inline void set(int pos) { w[pos >> 6] |= (1ULL << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline bool overlaps(const Bitset704& o) const {
        u64 acc = 0;
        for (int i = 0; i < BS_WORDS; ++i) acc |= (w[i] & o.w[i]);
        return acc != 0;
    }
    inline Bitset704 operator|(const Bitset704& o) const {
        Bitset704 r;
        for (int i = 0; i < BS_WORDS; ++i) r.w[i] = w[i] | o.w[i];
        return r;
    }
};

struct SqTable {
    int max_val = 0;
    u64 qr64_mask = 0;
    u64 qr63_mask = 0;
    u64 qr55_mask = 0;
    vector<u64> bits;
    vector<int> root_tbl;

    void init(int m) {
        max_val = m;
        qr64_mask = 0;
        for (int r = 0; r < 64; ++r) qr64_mask |= (1ULL << ((r * r) & 63));
        qr63_mask = 0;
        for (int r = 0; r < 63; ++r) qr63_mask |= (1ULL << ((r * r) % 63));
        qr55_mask = 0;
        for (int r = 0; r < 55; ++r) qr55_mask |= (1ULL << ((r * r) % 55));
        bits.assign((m >> 6) + 2, 0);
        root_tbl.assign(m + 1, -1);
        for (int r = 0; r * r <= m; ++r) {
            int q = r * r;
            bits[q >> 6] |= (1ULL << (q & 63));
            root_tbl[q] = r;
        }
    }

    inline int isqrt_pos(int x) const {
        if (x < 0 || x > max_val) return -1;
        if (!((qr64_mask >> (x & 63)) & 1ULL)) return -1;
        if (!((bits[x >> 6] >> (x & 63)) & 1ULL)) return -1;
        return root_tbl[x];
    }

    inline i64 isqrt64_fast(i64 x) const {
        if (x < 0) return -1;
        if (x <= max_val) return isqrt_pos((int)x);
        if (!((qr64_mask >> (x & 63)) & 1ULL)) return -1;
        if (!((qr63_mask >> (x % 63)) & 1ULL)) return -1;
        if (!((qr55_mask >> (x % 55)) & 1ULL)) return -1;
        i64 r = (i64)std::sqrt((double)x);
        while ((r + 1) * (r + 1) <= x) ++r;
        while (r * r > x) --r;
        return (r * r == x) ? r : -1;
    }
};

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

struct Row5 {
    int v[5];
    Bitset704 mask;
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

static double det4_on_1perp(const int X[5][5]) {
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

struct TransTables {
    array<array<int, 5>, 120> perm;
    array<int, 120> parity; // +1 or -1
    vector<pair<int, int>> pairs_221;
    array<int, 900> pair_parity;
};

static int perm_parity(const array<int, 5>& p) {
    int inv = 0;
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (p[i] > p[j]) ++inv;
    return (inv & 1) ? -1 : 1;
}

static TransTables build_trans_tables() {
    TransTables tt;
    array<int, 5> p = {0, 1, 2, 3, 4};
    int idx = 0;
    do {
        tt.perm[idx] = p;
        tt.parity[idx] = perm_parity(p);
        ++idx;
    } while (next_permutation(p.begin(), p.end()));

    for (int i = 0; i < 120; ++i) {
        for (int j = i + 1; j < 120; ++j) {
            int eq = 0;
            for (int r = 0; r < 5; ++r) if (tt.perm[i][r] == tt.perm[j][r]) ++eq;
            if (eq != 1) continue;
            int inv_j[5];
            for (int r = 0; r < 5; ++r) inv_j[tt.perm[j][r]] = r;
            int q[5];
            for (int r = 0; r < 5; ++r) q[r] = inv_j[tt.perm[i][r]];
            bool is_221 = true;
            for (int r = 0; r < 5; ++r) if (q[q[r]] != r) { is_221 = false; break; }
            if (is_221) {
                int pid = (int)tt.pairs_221.size();
                tt.pairs_221.push_back({i, j});
                tt.pair_parity[pid] = tt.parity[i]; // == tt.parity[j] since (2,2,1) is even
            }
        }
    }
    return tt;
}

static void find_cands_for_r0(
    const array<int, 5>& r0_arr, int k, bool d25_only, const SqTable& sq,
    const Bitset704& r0_mask, const vector<Bitset704>& adj_x, int xmax, vector<Row5>& out
) {
    out.clear();
    const int* r0 = r0_arr.data();
    int s2 = 4 * k;
    int a0 = r0[0], a1 = r0[1], a2 = r0[2], a3 = r0[3], a4 = r0[4];
    int p = a1 - a3;
    int q = a2 - a3;
    i64 A = 2LL * ((i64)p * p - (i64)p * q + (i64)q * q);

    for (int x0 = -xmax; x0 <= xmax; ++x0) {
        if (d25_only && r0_mask.has(x0 + xmax)) continue;
        const Bitset704& adj_x0 = adj_x[x0 + xmax];
        double disc_x4 = 4.0 * x0 * x0 - 16.0 * (4.0 * x0 * x0 - 12.0 * k);
        if (disc_x4 < 0) continue;
        double sd = sqrt(disc_x4);
        int x4_lo = max(-xmax, (int)ceil((-2.0 * x0 - sd) / 8.0) - 1);
        int x4_hi = min(xmax, (int)floor((-2.0 * x0 + sd) / 8.0) + 1);
        int p_lo = x4_lo + xmax, p_hi = x4_hi + xmax;
        if (p_lo > p_hi) continue;
        int w_lo = p_lo >> 6, w_hi = p_hi >> 6;
        i64 x0sq = (i64)x0 * x0;
        i64 a0x0 = (i64)a0 * x0;

        for (int w = w_lo; w <= w_hi; ++w) {
            u64 bits = adj_x0.w[w];
            if (d25_only) bits &= ~r0_mask.w[w];
            if (w == w_lo) bits &= (~0ULL << (p_lo & 63));
            if (w == w_hi && (p_hi & 63) < 63) bits &= ((1ULL << ((p_hi & 63) + 1)) - 1ULL);
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= bits - 1;
                int x4 = (w << 6) + b - xmax;
                if (d25_only && x4 == x0) continue;
                i64 S = -(i64)x0 - x4;
                i64 Q = (i64)s2 - x0sq - (i64)x4 * x4;
                if (3 * Q < S * S) continue;
                i64 D = -(i64)k - a0x0 - (i64)a4 * x4;
                i64 E = D - (i64)a3 * S;

            auto push_sol = [&](int x1, int x2, int x3) {
                if (x1 < -xmax || x1 > xmax || x2 < -xmax || x2 > xmax || x3 < -xmax || x3 > xmax) return;
                if ((i64)x1 * x1 + (i64)x2 * x2 + (i64)x3 * x3 != Q) return;
                if (x1 + x2 + x3 != S) return;
                if (a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3 + a4 * x4 != -k) return;
                int v[5] = {x0, x1, x2, x3, x4};
                if (d25_only) {
                    if (!has_5_distinct(v)) return;
                    if (r0_mask.has(x1 + xmax) || r0_mask.has(x2 + xmax) || r0_mask.has(x3 + xmax)) return;
                }
                auto canon = make_canon_row(v);
                if (canon < r0_arr) return;
                Row5 rw;
                rw.mask = Bitset704::zero();
                for (int t = 0; t < 5; ++t) {
                    rw.v[t] = v[t];
                    rw.mask.set(v[t] + xmax);
                }
                rw.sorted_canon = canon;
                out.push_back(rw);
            };

            if (p == 0 && q == 0) {
                if (E != 0) continue;
                int b1 = (int)floor(S / 3.0 - sqrt(max(0.0, 2.0 * (3 * Q - S * S) / 9.0))) - 1;
                int b2 = (int)ceil(S / 3.0 + sqrt(max(0.0, 2.0 * (3 * Q - S * S) / 9.0))) + 1;
                for (int x1 = b1; x1 <= b2; ++x1) {
                    i64 s23 = S - x1;
                    i64 q23 = Q - (i64)x1 * x1;
                    i64 d23 = 2 * q23 - s23 * s23;
                    i64 r23 = sq.isqrt64_fast(d23);
                    if (r23 < 0) continue;
                    if (((s23 + r23) & 1) == 0) {
                        int x2 = (int)((s23 + r23) / 2);
                        int x3 = (int)(s23 - x2);
                        push_sol(x1, x2, x3);
                        if (r23 != 0) push_sol(x1, x3, x2);
                    }
                }
            } else if (q == 0) {
                if (E % p != 0) continue;
                int x1 = (int)(E / p);
                i64 s23 = S - x1;
                i64 q23 = Q - (i64)x1 * x1;
                i64 d23 = 2 * q23 - s23 * s23;
                i64 r23 = sq.isqrt64_fast(d23);
                if (r23 < 0) continue;
                if (((s23 + r23) & 1) == 0) {
                    int x2 = (int)((s23 + r23) / 2);
                    int x3 = (int)(s23 - x2);
                    push_sol(x1, x2, x3);
                    if (r23 != 0) push_sol(x1, x3, x2);
                }
            } else {
                i64 Bh = (i64)(p - q) * q * S - (i64)(2 * p - q) * E;
                i64 C = E * E + (q * S - E) * (q * S - E) - (i64)q * q * Q;
                i64 disc = Bh * Bh - A * C;
                i64 sd1 = sq.isqrt64_fast(disc);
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
}

static void permute_to_diagonals(const int X[5][5], const TransTables& tt, int p1, int p2, int out[5][5]) {
    int inv_p2[5];
    for (int r = 0; r < 5; ++r) inv_p2[tt.perm[p2][r]] = r;
    int q[5];
    for (int r = 0; r < 5; ++r) q[r] = inv_p2[tt.perm[p1][r]];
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
            out[r][c] = X[rmap[r]][tt.perm[p1][rmap[c]]];
}

static string grid_json(const int X[5][5]) {
    ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << (r ? ",[" : "[");
        for (int c = 0; c < 5; ++c) oss << (c ? "," : "") << X[r][c];
        oss << "]";
    }
    oss << "]";
    return oss.str();
}

int main(int argc, char** argv) {
    int m_min = 2001;
    int m_max = 6000;
    bool d25_only = true;
    bool self_test = false;
    string out_best_json;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--mmin" && i + 1 < argc) m_min = stoi(argv[++i]);
        else if (arg == "--mmax" && i + 1 < argc) m_max = stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_best_json = argv[++i];
        else if (arg == "--self-test") self_test = true;
    }

    if (self_test) {
        m_min = 1891;
        m_max = 1891;
    }

    SqTable sq;
    sq.init(2 * 20 * m_max + 200);
    auto tt = build_trans_tables();
    auto t0 = chrono::steady_clock::now();

    i64 total_m_tested = 0;
    i64 total_semi_orbits = 0;
    i64 det_pos_tr0_violations = 0;
    i64 det_neg_tr0_cnt = 0;
    i64 det_neg_d0_exact_cnt = 0;
    i64 single_s2_exact_cnt = 0;
    i64 hits_24 = 0;
    i64 hits_23_t1 = 0;
    i64 hits_23_t2 = 0;
    i64 hits_22 = 0;
    double best_rel_gap = 1e18;
    int best_s2 = 0;
    int best_m = 0;
    int best_gap = 1e9;
    int best_X[5][5] = {};
    int best_single_d1_gap = 1e9;
    int best_single_s2 = 0;
    int best_single_m = 0;
    int best_single_X[5][5] = {};

    vector<Row5> cands;
    for (int m = m_min; m <= m_max; ++m) {
        if (!is_squarefree(m) || !hasse_norm_ok(m)) continue;
        int k = 5 * m;
        int s2 = 4 * k; // 20 * m
        int xmax = (int)std::sqrt(3.2 * k) + 1;
        int M = (int)std::sqrt((double)s2);
        if (xmax > M) xmax = M;
        if (xmax > MAX_X) {
            cerr << "Error: xmax=" << xmax << " exceeds MAX_X=" << MAX_X << "\n";
            return 2;
        }
        total_m_tested++;

        // Fast exact r0_list generation using Cauchy-Schwarz quadratic bounds
        vector<array<int, 5>> r0_list;
        vector<Bitset704> adj_x(2 * xmax + 1, Bitset704::zero());
        for (int a0 = 2; a0 <= xmax; ++a0) {
            int rem1 = s2 - a0 * a0;
            // 4 a1^2 + 2 a0 a1 + a0^2 - 3 rem1 <= 0
            double d1 = 4.0 * a0 * a0 - 16.0 * (a0 * a0 - 3.0 * rem1);
            if (d1 < 0) continue;
            double sd1 = sqrt(d1);
            int a1_lo = max(-xmax, (int)ceil((-2.0 * a0 - sd1) / 8.0) - 1);
            int a1_hi = min(a0 - 1, (int)floor((-2.0 * a0 + sd1) / 8.0) + 1);
            for (int a1 = a1_hi; a1 >= a1_lo; --a1) {
                int rem2 = rem1 - a1 * a1;
                int s2sum = a0 + a1;
                // 3 a2^2 + 2 s2sum a2 + s2sum^2 - 2 rem2 <= 0
                double d2 = 4.0 * s2sum * s2sum - 12.0 * (s2sum * s2sum - 2.0 * rem2);
                if (d2 < 0) continue;
                double sd2 = sqrt(d2);
                int a2_lo = max(-xmax, (int)ceil((-2.0 * s2sum - sd2) / 6.0) - 1);
                int a2_hi = min(a1 - 1, (int)floor((-2.0 * s2sum + sd2) / 6.0) + 1);
                for (int a2 = a2_hi; a2 >= a2_lo; --a2) {
                    int rem_sq = rem2 - a2 * a2;
                    int s34 = -(s2sum + a2);
                    int disc34 = 2 * rem_sq - s34 * s34;
                    int r34 = sq.isqrt_pos(disc34);
                    if (r34 <= 0 || ((s34 + r34) & 1)) continue;
                    int a3 = (s34 + r34) / 2;
                    int a4 = s34 - a3;
                    if (!(a2 > a3 && a3 > a4)) continue;
                    array<int, 5> arr = {a0, a1, a2, a3, a4};
                    for (int u = 0; u < 5; ++u) {
                        for (int w = u + 1; w < 5; ++w) {
                            adj_x[arr[u] + xmax].set(arr[w] + xmax);
                            adj_x[arr[w] + xmax].set(arr[u] + xmax);
                            adj_x[-arr[u] + xmax].set(-arr[w] + xmax);
                            adj_x[-arr[w] + xmax].set(-arr[u] + xmax);
                        }
                    }
                    array<int, 5> neg = {-a4, -a3, -a2, -a1, -a0};
                    if (neg < arr) continue;
                    r0_list.push_back(arr);
                }
            }
        }

        set<array<int, 25>> seen_m;
        i64 m_semi = 0;

        for (const auto& r0_arr : r0_list) {
            Bitset704 r0_mask = Bitset704::zero();
            for (int c = 0; c < 5; ++c) r0_mask.set(r0_arr[c] + xmax);

            find_cands_for_r0(r0_arr, k, d25_only, sq, r0_mask, adj_x, xmax, cands);
            int nc = (int)cands.size();
            if (nc < 3) continue;
            vector<Row5>& fcands = cands;

            int nwords = (nc + 63) / 64;
            vector<u64> adj((size_t)nc * nwords, 0ULL);
            for (int i = 0; i < nc; ++i) {
                for (int j = i + 1; j < nc; ++j) {
                    int dot = 0;
                    for (int c = 0; c < 5; ++c) dot += fcands[i].v[c] * fcands[j].v[c];
                    if (dot != -k) continue;
                    if (fcands[i].mask.overlaps(fcands[j].mask)) continue;
                    adj[(size_t)i * nwords + (j >> 6)] |= (1ULL << (j & 63));
                }
            }

            for (int i = 0; i < nc; ++i) {
                const u64* ai = &adj[(size_t)i * nwords];
                for (int j = i + 1; j < nc; ++j) {
                    if (!((ai[j >> 6] >> (j & 63)) & 1ULL)) continue;
                    const u64* aj = &adj[(size_t)j * nwords];
                    Bitset704 used_0ij = r0_mask | fcands[i].mask | fcands[j].mask;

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

                            if (fcands[l].mask.overlaps(used_0ij)) continue;
                            Bitset704 used_0ijl = used_0ij | fcands[l].mask;

                            int r4[5];
                            bool clash_r4 = false;
                            for (int c = 0; c < 5; ++c) {
                                r4[c] = -(r0_arr[c] + fcands[i].v[c] + fcands[j].v[c] + fcands[l].v[c]);
                                if (r4[c] < -xmax || r4[c] > xmax || used_0ijl.has(r4[c] + xmax)) {
                                    clash_r4 = true;
                                    break;
                                }
                            }
                            if (clash_r4) continue;
                            if (!has_5_distinct(r4)) continue;
                            if (make_canon_row(r4) < r0_arr) continue;

                            int X[5][5];
                            for (int c = 0; c < 5; ++c) {
                                X[0][c] = r0_arr[c];
                                X[1][c] = fcands[i].v[c];
                                X[2][c] = fcands[j].v[c];
                                X[3][c] = fcands[l].v[c];
                                X[4][c] = r4[c];
                            }

                            array<int, 25> key;
                            array<array<int, 5>, 5> rows_s;
                            for (int r = 0; r < 5; ++r)
                                for (int c = 0; c < 5; ++c) rows_s[r][c] = X[r][c];
                            sort(rows_s.begin(), rows_s.end());
                            for (int r = 0; r < 5; ++r)
                                for (int c = 0; c < 5; ++c) key[r * 5 + c] = rows_s[r][c];
                            if (!seen_m.insert(key).second) continue;

                            m_semi++;
                            total_semi_orbits++;

                            double det_base = det4_on_1perp(X);
                            int sgn_base = (det_base > 0.0) ? 1 : -1;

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

                                if (s2t == s2) single_s2_exact_cnt++;
                                if (s1t == 0) {
                                    if (tt.parity[tid] * sgn_base > 0) {
                                        det_pos_tr0_violations++;
                                    } else {
                                        det_neg_tr0_cnt++;
                                        if (s2t == s2) det_neg_d0_exact_cnt++;
                                        int d1_gap = abs(s2t - s2);
                                        if (d1_gap < best_single_d1_gap) {
                                            best_single_d1_gap = d1_gap;
                                            best_single_s2 = s2;
                                            best_single_m = m;
                                            for (int r = 0; r < 5; ++r)
                                                for (int c = 0; c < 5; ++c)
                                                    best_single_X[r][c] = X[r][tt.perm[tid][c]];
                                        }
                                    }
                                }
                            }

                            // Fast det < 0 pruning: only check the 450 (2,2,1) pairs with det < 0!
                            for (int pid = 0; pid < (int)tt.pairs_221.size(); ++pid) {
                                if (tt.pair_parity[pid] * sgn_base > 0) continue; // det > 0 cannot have S1=0!
                                int p1 = tt.pairs_221[pid].first;
                                int p2 = tt.pairs_221[pid].second;
                                int s1_ok = (t_s1[p1] == 0) + (t_s1[p2] == 0);
                                int s2_ok = (t_s2[p1] == s2) + (t_s2[p2] == s2);
                                int extra = s1_ok + s2_ok;

                                if (extra == 4) {
                                    hits_24++;
                                    int Xp[5][5];
                                    permute_to_diagonals(X, tt, p1, p2, Xp);
                                    cout << "HIT_24_24 m=" << m << " k=" << k << " S2=" << s2
                                         << " grid=" << grid_json(Xp) << "\n";
                                    cout.flush();
                                } else if (extra == 3) {
                                    if (s1_ok == 2) hits_23_t1++;
                                    else hits_23_t2++;
                                    int Xp[5][5];
                                    permute_to_diagonals(X, tt, p1, p2, Xp);
                                    cout << "HIT_23_24 type=" << (s1_ok == 2 ? 1 : 2)
                                         << " m=" << m << " k=" << k << " S2=" << s2
                                         << " grid=" << grid_json(Xp) << "\n";
                                    cout.flush();
                                } else if (s1_ok == 2) {
                                    hits_22++;
                                    int gap = abs(t_s2[p1] - s2) + abs(t_s2[p2] - s2);
                                    double rel = (double)gap / (double)s2;
                                    if (rel < best_rel_gap) {
                                        best_rel_gap = rel;
                                        best_s2 = s2;
                                        best_m = m;
                                        best_gap = gap;
                                        permute_to_diagonals(X, tt, p1, p2, best_X);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (m_semi > 0 && (self_test || m % 200 < 5 || m_semi >= 400)) {
            cout << "M m=" << m << " k=" << k << " S2=" << s2 << " semi_orbits=" << m_semi << "\n";
        }
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "DONE m=[" << m_min << "," << m_max << "] m_tested=" << total_m_tested
         << " semi_orbits=" << total_semi_orbits
         << " det_pos_tr0_violations=" << det_pos_tr0_violations
         << " det_neg_tr0=" << det_neg_tr0_cnt
         << " det_neg_d0_exact=" << det_neg_d0_exact_cnt
         << " single_s2_exact=" << single_s2_exact_cnt
         << " hits_24=" << hits_24
         << " hits_23_t1=" << hits_23_t1 << " hits_23_t2=" << hits_23_t2
         << " hits_22=" << hits_22
         << " best_rel_gap=" << best_rel_gap << " best_m=" << best_m << " best_S2=" << best_s2 << " best_gap=" << best_gap
         << " best_single_d1_gap=" << best_single_d1_gap << " best_single_m=" << best_single_m
         << " sec=" << sec << "\n";
    if (best_s2 > 0) {
        cout << "BEST_22_GRID " << grid_json(best_X) << "\n";
    }
    if (best_single_s2 > 0) {
        cout << "BEST_SINGLE_D0_GRID " << grid_json(best_single_X) << "\n";
    }
    if (!out_best_json.empty() && best_s2 > 0) {
        ofstream fout(out_best_json);
        fout << grid_json(best_X) << "\n";
    }
    if (self_test) {
        bool ok = (det_pos_tr0_violations == 0 && total_semi_orbits > 0 && hits_22 > 0);
        cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }
    return 0;
}
