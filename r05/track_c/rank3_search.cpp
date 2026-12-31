// Round 5 Track C: Exact Integer Search for Rank-3 Semi-Bimagic (20/24), 22/24, 23/24, and 24/24 Squares
// For small primitive right-nullvectors v in 1_5^perp(Z) (sorted v0 <= v1 <= v2 <= v3 <= v4, sum v = 0),
// enumerates all L_v lattice rows (sum x = 0, v.x = 0, sum x^2 <= S2_max), buckets by S2,
// solves 5-row exact semi-bimagic systems via 3-row + exact-2-row quadratic lookup,
// and evaluates all 120 transversals & 900 (2,2,1) transversal pairs (covering all 120 permutations of v).
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using i64 = long long;
using u64 = uint64_t;

static constexpr int MAX_B_RK3 = 320; // supports S2 <= 128,000
static constexpr int BS_WORDS = 11;   // 11 * 64 = 704 >= 2*320 + 1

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
    vector<u64> bits;
    vector<int> root_tbl;

    void init(int m) {
        max_val = m;
        qr64_mask = 0;
        for (int r = 0; r < 64; ++r) qr64_mask |= (1ULL << ((r * r) & 63));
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
};

struct TransTables {
    array<array<int, 5>, 120> perm;
    vector<pair<int, int>> pairs_221;
};

static TransTables build_trans_tables() {
    TransTables tt;
    array<int, 5> p = {0, 1, 2, 3, 4};
    int idx = 0;
    do { tt.perm[idx++] = p; } while (next_permutation(p.begin(), p.end()));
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
            if (is_221) tt.pairs_221.push_back({i, j});
        }
    }
    return tt;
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

struct RowVec {
    int v[5];
    int s2;
    Bitset704 mask;
    bool operator<(const RowVec& o) const {
        for (int i = 0; i < 5; ++i) if (v[i] != o.v[i]) return v[i] < o.v[i];
        return false;
    }
};

static inline bool has_5_distinct(const int v[5]) {
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (v[i] == v[j]) return false;
    return true;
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

static int rank_exact(const int X[5][5]) {
    double M[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) M[r][c] = (double)X[r][c];
    int rk = 0;
    for (int c = 0; c < 4; ++c) {
        int piv = -1;
        double best = 1e-9;
        for (int r = rk; r < 4; ++r) {
            if (fabs(M[r][c]) > best) { best = fabs(M[r][c]); piv = r; }
        }
        if (piv < 0) continue;
        if (piv != rk) for (int j = c; j < 4; ++j) swap(M[rk][j], M[piv][j]);
        for (int r = rk + 1; r < 4; ++r) {
            double f = M[r][c] / M[rk][c];
            for (int j = c; j < 4; ++j) M[r][j] -= f * M[rk][j];
        }
        ++rk;
    }
    return rk;
}

// Enumerate all primitive sorted v = (v0 <= v1 <= v2 <= v3 <= v4) with sum v = 0, ||v||_inf <= vmax
// Skip v with 4 equal entries (forces a column of zeros => <= 21 distinct).
static vector<array<int, 5>> gen_nullvectors(int vmax) {
    set<array<int, 5>> uniq;
    for (int v0 = -vmax; v0 < 0; ++v0) {
        for (int v1 = v0; v1 <= vmax; ++v1) {
            for (int v2 = v1; v2 <= vmax; ++v2) {
                for (int v3 = v2; v3 <= vmax; ++v3) {
                    int v4 = -(v0 + v1 + v2 + v3);
                    if (v4 < v3 || v4 > vmax) continue;
                    int g = std::gcd(std::gcd(abs(v0), abs(v1)), std::gcd(abs(v2), std::gcd(abs(v3), abs(v4))));
                    if (g != 1) continue;
                    // Skip if 4 entries equal (v1==v4 or v0==v3), since that forces a whole column == 0!
                    if (v1 == v4 || v0 == v3) continue;
                    // Canonicalize up to negation (X v = 0 <=> X (-v) = 0)
                    array<int, 5> arr = {v0, v1, v2, v3, v4};
                    array<int, 5> neg = {-v4, -v3, -v2, -v1, -v0};
                    uniq.insert(min(arr, neg));
                }
            }
        }
    }
    return vector<array<int, 5>>(uniq.begin(), uniq.end());
}

static void generate_lv_rows(const array<int, 5>& v, int s2_max, vector<vector<RowVec>>& buckets) {
    int B = min(MAX_B_RK3, (int)floor(sqrt(0.8 * s2_max)) + 1);
    int v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3], v4 = v[4];
    i64 delta = (i64)v4 - v0; // > 0

    // x4 = ((v0 - v3)*x3 + tbeta4) / delta, x0 = ((v3 - v4)*x3 + tbeta0) / delta
    i64 a4 = v0 - v3;
    i64 a0 = v3 - v4;
    i64 A3 = delta * delta + a4 * a4 + a0 * a0; // > 0

    // Bound x1, x2 using x1^2 + x2^2 <= s2_max
    for (int x1 = -B; x1 <= B; ++x1) {
        int rem1 = s2_max - x1 * x1;
        if (rem1 < 0) continue;
        int x2_lim = min(B, (int)floor(sqrt((double)rem1)) + 1);
        for (int x2 = -x2_lim; x2 <= x2_lim; ++x2) {
            int rem2 = rem1 - x2 * x2;
            if (rem2 < 0) continue;
            i64 s12 = x1 + x2;
            i64 d12 = (i64)v1 * x1 + (i64)v2 * x2;
            i64 tb4 = -d12 + (i64)v0 * s12;
            i64 tb0 = -delta * s12 - tb4; // = d12 - v4 * s12

            // Quadratic A3 * x3^2 + 2*B3 * x3 + C3 <= 0
            i64 B3 = a4 * tb4 + a0 * tb0;
            i64 C3 = tb4 * tb4 + tb0 * tb0 - delta * delta * (i64)rem2;
            i64 disc = B3 * B3 - A3 * C3;
            if (disc < 0) continue;
            double sd = sqrt((double)disc);
            int x3_lo = max(-B, (int)ceil((-(double)B3 - sd) / (double)A3) - 1);
            int x3_hi = min(B, (int)floor((-(double)B3 + sd) / (double)A3) + 1);

            for (int x3 = x3_lo; x3 <= x3_hi; ++x3) {
                i64 num4 = tb4 + a4 * x3;
                if (num4 % delta != 0) continue;
                int x4 = (int)(num4 / delta);
                if (x4 < -B || x4 > B) continue;
                int x0 = (int)(-s12 - x3 - (i64)x4);
                if (x0 < -B || x0 > B) continue;
                int s2 = x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4;
                if (s2 < 260 || s2 > s2_max || (s2 & 1)) continue;
                int row[5] = {x0, x1, x2, x3, x4};
                if (!has_5_distinct(row)) continue;

                RowVec rv;
                rv.s2 = s2;
                rv.mask = Bitset704::zero();
                for (int c = 0; c < 5; ++c) {
                    rv.v[c] = row[c];
                    rv.mask.set(row[c] + MAX_B_RK3);
                }
                buckets[s2 >> 1].push_back(rv);
            }
        }
    }
}

static vector<array<int, 5>> rep_nullvectors() {
    return {
        {-2, -1, 0, 1, 2},
        {-3, -1, 0, 1, 3},
        {-3, -2, 0, 1, 4},
        {-4, -1, 0, 2, 3},
        {-2, 0, 0, 1, 1},
        {-1, -1, 0, 1, 1},
        {-3, -1, 1, 1, 2},
        {-4, -2, 1, 2, 3},
        {-2, -1, -1, 1, 3},
        {-5, 0, 1, 2, 2},
        {-5, -1, 1, 2, 3},
        {-3, -2, 1, 1, 3},
    };
}

static vector<array<int, 5>> fast_rep_nullvectors() {
    return {
        {-3, -2, 0, 1, 4},
        {-4, -1, 0, 2, 3},
        {-4, -2, 1, 2, 3},
        {-5, -1, 1, 2, 3},
    };
}

int main(int argc, char** argv) {
    int vmax = 4;
    int s2_max = 60000;
    bool rep_only = false;
    bool fast_rep = false;
    string out_json;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--vmax" && i + 1 < argc) vmax = stoi(argv[++i]);
        else if (arg == "--s2max" && i + 1 < argc) s2_max = stoi(argv[++i]);
        else if (arg == "--rep") rep_only = true;
        else if (arg == "--fast-rep") fast_rep = true;
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    SqTable sq;
    sq.init(2 * s2_max + 200);
    auto tt = build_trans_tables();
    auto vs = fast_rep ? fast_rep_nullvectors() : (rep_only ? rep_nullvectors() : gen_nullvectors(vmax));
    auto t0 = chrono::steady_clock::now();

    cout << "RANK3_SEARCH vmax=" << vmax << " rep=" << rep_only << " num_v=" << vs.size() << " s2_max=" << s2_max << "\n";
    cout.flush();

    i64 total_buckets_nonempty = 0;
    i64 total_semi_20 = 0;
    i64 total_hits_22 = 0, total_hits_23 = 0, total_hits_24 = 0;
    double best_rel_gap = 1e18;
    int best_s2 = 0;
    int best_X[5][5]{};
    array<int, 5> best_v{};

    vector<vector<RowVec>> buckets((s2_max >> 1) + 1);

    for (size_t vi = 0; vi < vs.size(); ++vi) {
        const auto& v = vs[vi];
        for (auto& b : buckets) b.clear();
        generate_lv_rows(v, s2_max, buckets);

        i64 v_semi = 0, v_h22 = 0, v_h23 = 0, v_h24 = 0;
        for (int s2h = 130; s2h <= (s2_max >> 1); ++s2h) {
            auto& rows = buckets[s2h];
            if ((int)rows.size() < 5) continue;
            int s2 = s2h * 2;
            total_buckets_nonempty++;

            sort(rows.begin(), rows.end());
            int n = (int)rows.size();

            set<array<int, 25>> seen_s2;

            for (int i0 = 0; i0 < n; ++i0) {
                const auto& r0 = rows[i0];
                // Negation symmetry: since rows contains both r and -r, the minimum row r0 in col0 has r0.v[0] < 0!
                if (r0.v[0] >= 0) break;
                for (int i1 = i0 + 1; i1 < n; ++i1) {
                    const auto& r1 = rows[i1];
                    int s01_0 = r0.v[0] + r1.v[0];
                    int q01_0 = r0.v[0]*r0.v[0] + r1.v[0]*r1.v[0];
                    if (3 * (s2 - q01_0) < s01_0 * s01_0) continue;
                    if (r1.mask.overlaps(r0.mask)) continue;
                    Bitset704 u01 = r0.mask | r1.mask;

                    // Binary search bounds for r2.v[0] from 4 x^2 + 2 s01_0 x + s01_0^2 - 3(s2 - q01_0) <= 0
                    double d_x2 = 4.0 * s01_0 * s01_0 - 16.0 * ((double)s01_0 * s01_0 - 3.0 * (s2 - q01_0));
                    if (d_x2 < 0) continue;
                    double sd_x2 = sqrt(d_x2);
                    int x2_lo = (int)ceil((-2.0 * s01_0 - sd_x2) / 8.0) - 1;
                    int x2_hi = (int)floor((-2.0 * s01_0 + sd_x2) / 8.0) + 1;

                    int i2_start = i1 + 1;
                    if (i2_start >= n) continue;
                    if (rows[i2_start].v[0] < x2_lo) {
                        auto it_lo = lower_bound(rows.begin() + i2_start, rows.end(), x2_lo,
                            [](const RowVec& rw, int val) { return rw.v[0] < val; });
                        i2_start = (int)(it_lo - rows.begin());
                    }

                    for (int i2 = i2_start; i2 < n && rows[i2].v[0] <= x2_hi; ++i2) {
                        const auto& r2 = rows[i2];
                        // Check col 0 disc FIRST (cheapest filter!)
                        int sc0 = s01_0 + r2.v[0];
                        int qc0 = q01_0 + r2.v[0]*r2.v[0];
                        int disc0 = 2 * (s2 - qc0) - sc0 * sc0;
                        int dc0 = sq.isqrt_pos(disc0);
                        if (dc0 <= 0 || (((-sc0 - dc0) & 1) != 0)) continue;

                        if (r2.mask.overlaps(u01)) continue;

                        int S[5], d[5];
                        S[0] = -sc0; d[0] = dc0;
                        bool cols_ok = true;
                        for (int c = 1; c < 5; ++c) {
                            int sc = r0.v[c] + r1.v[c] + r2.v[c];
                            int qc = r0.v[c]*r0.v[c] + r1.v[c]*r1.v[c] + r2.v[c]*r2.v[c];
                            int disc = 2 * (s2 - qc) - sc * sc;
                            int dc = sq.isqrt_pos(disc);
                            if (dc <= 0 || (((-sc - dc) & 1) != 0)) { cols_ok = false; break; }
                            S[c] = -sc;
                            d[c] = dc;
                        }
                        if (!cols_ok) continue;

                        Bitset704 u012 = u01 | r2.mask;
                        int cand3_0[2] = {(S[0] - d[0]) / 2, (S[0] + d[0]) / 2};
                        for (int sw0 = 0; sw0 < 2; ++sw0) {
                            int x30 = cand3_0[sw0];
                            auto it_begin = lower_bound(rows.begin() + i2 + 1, rows.end(), x30,
                                [](const RowVec& rw, int val) { return rw.v[0] < val; });
                            for (int i3 = (int)(it_begin - rows.begin()); i3 < n && rows[i3].v[0] == x30; ++i3) {
                                const auto& r3 = rows[i3];
                                if (r3.mask.overlaps(u012)) continue;
                                // Check r3[c] is one of {(S[c]-d[c])/2, (S[c]+d[c])/2} and compute r4
                                int r4v[5];
                                bool match = true;
                                Bitset704 u0123 = u012 | r3.mask;
                                for (int c = 0; c < 5; ++c) {
                                    int a = (S[c] - d[c]) / 2, b = (S[c] + d[c]) / 2;
                                    if (r3.v[c] == a) r4v[c] = b;
                                    else if (r3.v[c] == b) r4v[c] = a;
                                    else { match = false; break; }
                                    if (u0123.has(r4v[c] + MAX_B_RK3)) { match = false; break; }
                                }
                                if (!match) continue;
                                if (!has_5_distinct(r4v)) continue;
                                // Check r4 is in rows (actually r4 is automatically in L_v because -(r0+r1+r2+r3) is in L_v and sum r4^2 = S2!)
                                // Wait: check i4 > i3 by comparing r3 < r4v!
                                bool r3_lt_r4 = false;
                                for (int c = 0; c < 5; ++c) {
                                    if (r3.v[c] != r4v[c]) { r3_lt_r4 = (r3.v[c] < r4v[c]); break; }
                                }
                                if (!r3_lt_r4) continue;

                                int X[5][5];
                                for (int c = 0; c < 5; ++c) {
                                    X[0][c] = r0.v[c]; X[1][c] = r1.v[c]; X[2][c] = r2.v[c];
                                    X[3][c] = r3.v[c]; X[4][c] = r4v[c];
                                }
                                array<int, 25> key;
                                for (int r = 0; r < 5; ++r)
                                    for (int c = 0; c < 5; ++c) key[r * 5 + c] = X[r][c];
                                if (!seen_s2.insert(key).second) continue;

                                int rk = rank_exact(X);
                                if (rk > 3) continue; // should always be <= 3

                                v_semi++; total_semi_20++;

                                int t_s1[120], t_s2[120];
                                for (int tid = 0; tid < 120; ++tid) {
                                    int s1t = 0, s2t = 0;
                                    for (int r = 0; r < 5; ++r) {
                                        int val = X[r][tt.perm[tid][r]];
                                        s1t += val;
                                        s2t += val * val;
                                    }
                                    t_s1[tid] = s1t; t_s2[tid] = s2t;
                                }

                                for (const auto& pr : tt.pairs_221) {
                                    int p1 = pr.first, p2 = pr.second;
                                    int s1_ok = (t_s1[p1] == 0) + (t_s1[p2] == 0);
                                    int s2_ok = (t_s2[p1] == s2) + (t_s2[p2] == s2);
                                    int extra = s1_ok + s2_ok;
                                    if (extra == 4) {
                                        v_h24++; total_hits_24++;
                                        int Xp[5][5]; permute_to_diagonals(X, tt, p1, p2, Xp);
                                        cout << "HIT_RK3_24_24 v=[" << v[0] << "," << v[1] << "," << v[2] << "," << v[3] << "," << v[4]
                                             << "] S2=" << s2 << " rk=" << rk << " grid=" << grid_json(Xp) << "\n";
                                    } else if (extra == 3) {
                                        v_h23++; total_hits_23++;
                                        int Xp[5][5]; permute_to_diagonals(X, tt, p1, p2, Xp);
                                        cout << "HIT_RK3_23_24 type=" << (s1_ok == 2 ? 1 : 2)
                                             << " v=[" << v[0] << "," << v[1] << "," << v[2] << "," << v[3] << "," << v[4]
                                             << "] S2=" << s2 << " rk=" << rk << " grid=" << grid_json(Xp) << "\n";
                                    } else if (s1_ok == 2) {
                                        v_h22++; total_hits_22++;
                                        int gap = abs(t_s2[p1] - s2) + abs(t_s2[p2] - s2);
                                        double rel = (double)gap / (double)s2;
                                        if (rel < best_rel_gap) {
                                            best_rel_gap = rel;
                                            best_s2 = s2;
                                            best_v = v;
                                            permute_to_diagonals(X, tt, p1, p2, best_X);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cout << "V=[" << v[0] << "," << v[1] << "," << v[2] << "," << v[3] << "," << v[4]
             << "] semi20=" << v_semi << " h22=" << v_h22 << " h23=" << v_h23 << " h24=" << v_h24
             << " dt=" << chrono::duration<double>(chrono::steady_clock::now() - t0).count() << "s\n";
        cout.flush();
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "DONE_RK3_SEARCH num_v=" << vs.size() << " s2_max=" << s2_max
         << " nonempty_buckets=" << total_buckets_nonempty
         << " semi20=" << total_semi_20
         << " hits_22=" << total_hits_22 << " hits_23=" << total_hits_23 << " hits_24=" << total_hits_24
         << " best_rel_gap=" << best_rel_gap << " best_S2=" << best_s2
         << " best_v=[" << best_v[0] << "," << best_v[1] << "," << best_v[2] << "," << best_v[3] << "," << best_v[4] << "]"
         << " sec=" << sec << "\n";
    if (best_s2 > 0) {
        cout << "BEST_RK3_22_GRID " << grid_json(best_X) << "\n";
        if (!out_json.empty()) {
            ofstream fout(out_json);
            fout << grid_json(best_X) << "\n";
        }
    }
    return 0;
}
