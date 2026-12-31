// Round 12 Track A: Exact Rational Eigenvector Parameterization Strike on W_80(Q).
// Strictly single-threaded (no OpenMP, no std::thread).
// Every Q in O^-(1_5^perp, Q) with Q^4 = I_5|_{1_5^perp} has exact form:
//   Q = v_+ v_+^T / ||v_+||^2 - v_- v_-^T / ||v_-||^2 +/- J_P
// where v_+, v_- in 1_5^perp(Z) are primitive orthogonal integer vectors with
//   5 * ||v_+||^2 * ||v_-||^2 = d^2
// and (J_P x)_i = (1/d) * det(1, v_+, v_-, x, e_i).
//
// Build: g++ -O3 -std=c++17 -march=native hunt_w80_eigenvectors.cpp -o hunt_w80_eigenvectors

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using i64 = long long;
using i128 = __int128_t;

static string i128_to_str(i128 x) {
    if (x == 0) return "0";
    bool neg = x < 0;
    if (neg) x = -x;
    string s;
    while (x > 0) {
        s.push_back(char('0' + (int)(x % 10)));
        x /= 10;
    }
    if (neg) s.push_back('-');
    reverse(s.begin(), s.end());
    return s;
}

static i64 gcd64(i64 a, i64 b) {
    a = abs(a); b = abs(b);
    while (b) { i64 t = a % b; a = b; b = t; }
    return a;
}

static i128 gcd128(i128 a, i128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) { i128 t = a % b; a = b; b = t; }
    return a;
}

static i64 lcm64(i64 a, i64 b) {
    return (a / gcd64(a, b)) * b;
}

static int sqfree(int n) {
    int r = 1;
    for (int p = 2; p * p <= n; ++p) {
        if (n % p == 0) {
            int cnt = 0;
            while (n % p == 0) { n /= p; cnt ^= 1; }
            if (cnt) r *= p;
        }
    }
    if (n > 1) r *= n;
    return r;
}

// 5x5 integer determinant of columns (c0, c1, c2, c3, c4)
static i64 det5_cols(const i64 c0[5], const i64 c1[5], const i64 c2[5], const i64 c3[5], const i64 c4[5]) {
    i64 m[5][5];
    for (int r = 0; r < 5; ++r) {
        m[r][0] = c0[r]; m[r][1] = c1[r]; m[r][2] = c2[r]; m[r][3] = c3[r]; m[r][4] = c4[r];
    }
    int p[5] = {0, 1, 2, 3, 4};
    i64 sum = 0;
    do {
        int inv = 0;
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (p[i] > p[j]) ++inv;
        i64 prod = m[0][p[0]] * m[1][p[1]] * m[2][p[2]] * m[3][p[3]] * m[4][p[4]];
        sum += (inv & 1) ? -prod : prod;
    } while (next_permutation(p, p + 5));
    return sum;
}

// M_P[i][j] = det(1, v_+, v_-, e_j, e_i), so (J_P x)_i = (1/d) det(1, v_+, v_-, x, e_i)
static array<array<i64, 5>, 5> build_MP(const int vp[5], const int vm[5]) {
    array<array<i64, 5>, 5> M{};
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            int rem[3], idx = 0;
            for (int x = 0; x < 5; ++x) if (x != i && x != j) rem[idx++] = x;
            int p = rem[0], q = rem[1], r = rem[2];
            int perm[5] = {p, q, r, j, i};
            int inv = 0;
            for (int u = 0; u < 5; ++u)
                for (int v = u + 1; v < 5; ++v)
                    if (perm[u] > perm[v]) ++inv;
            int sgn = (inv % 2 == 0) ? 1 : -1;
            i64 det3 = ((i64)vp[q] * vm[r] - (i64)vp[r] * vm[q])
                     - ((i64)vp[p] * vm[r] - (i64)vp[r] * vm[p])
                     + ((i64)vp[p] * vm[q] - (i64)vp[q] * vm[p]);
            i64 val = sgn * det3;
            M[i][j] = val;
            M[j][i] = -val;
        }
    }
    return M;
}

// Build the 8 doubly-diagonal 5x5 Latin squares (matching r06/r08/r10/r11 ordering)
static vector<array<int, 25>> build_latins8() {
    vector<array<int, 5>> perms;
    array<int, 5> p = {0, 1, 2, 3, 4};
    do { perms.push_back(p); } while (next_permutation(p.begin(), p.end()));
    vector<array<int, 25>> out;
    vector<array<int, 5>> rows = {{0, 1, 2, 3, 4}};
    auto bt = [&](auto& self) -> void {
        int r = (int)rows.size();
        if (r == 5) {
            bool d0[5] = {}, d1[5] = {};
            for (int i = 0; i < 5; ++i) { d0[rows[i][i]] = true; d1[rows[i][4 - i]] = true; }
            bool ok = true;
            for (int i = 0; i < 5; ++i) if (!d0[i] || !d1[i]) ok = false;
            if (ok) {
                array<int, 25> flat{};
                for (int rr = 0; rr < 5; ++rr)
                    for (int cc = 0; cc < 5; ++cc)
                        flat[rr * 5 + cc] = rows[rr][cc];
                out.push_back(flat);
            }
            return;
        }
        for (const auto& pr : perms) {
            bool bad = false;
            for (int rp = 0; rp < r && !bad; ++rp)
                for (int c = 0; c < 5; ++c)
                    if (rows[rp][c] == pr[c]) { bad = true; break; }
            for (int rp = 0; rp < r && !bad; ++rp)
                if (rows[rp][rp] == pr[r] || rows[rp][4 - rp] == pr[4 - r]) bad = true;
            if (!bad && pr[r] == pr[4 - r] && r != 2) bad = true;
            if (!bad) {
                rows.push_back(pr);
                self(self);
                rows.pop_back();
            }
        }
    };
    bt(bt);
    assert(out.size() == 8);
    return out;
}

static bool is_in_latin(const array<array<i128, 5>, 5>& Z, const array<int, 25>& lat) {
    bool seen[5] = {};
    i128 val[5] = {};
    for (int k = 0; k < 25; ++k) {
        int s = lat[k];
        i128 v = Z[k / 5][k % 5];
        if (!seen[s]) { seen[s] = true; val[s] = v; }
        else if (val[s] != v) return false;
    }
    return true;
}

static bool is_in_upi(const array<array<i128, 5>, 5>& Z, const array<int, 5>& pi) {
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (Z[pi[i]][j] != Z[pi[j]][i]) return false;
    return true;
}

struct Vec5 {
    int v[5];
    int norm2;
};

static inline int mod3_pos(int x) {
    int r = x % 3;
    return r < 0 ? r + 3 : r;
}

static inline int mod6_code(const int v[5]) {
    int m2 = (v[0] & 1) | ((v[1] & 1) << 1) | ((v[2] & 1) << 2) | ((v[3] & 1) << 3);
    int m3 = mod3_pos(v[0]) + 3 * mod3_pos(v[1]) + 9 * mod3_pos(v[2]) + 27 * mod3_pos(v[3]);
    return m2 * 81 + m3;
}

struct TransData {
    vector<array<int, 5>> perms;
    // Transversal pair info for 1-intersecting pairs
    struct PairInfo {
        int i, j;
        bool is_inv221;
        int ro[5]; // row order to map i -> D0 and j -> D1 (if is_inv221)
    };
    vector<PairInfo> inter1;
    vector<array<int, 25>> latins;
};

static TransData build_trans_data() {
    TransData td;
    array<int, 5> p = {0, 1, 2, 3, 4};
    do { td.perms.push_back(p); } while (next_permutation(p.begin(), p.end()));
    for (int i = 0; i < 120; ++i) {
        for (int j = i + 1; j < 120; ++j) {
            int same = 0;
            for (int r = 0; r < 5; ++r) if (td.perms[i][r] == td.perms[j][r]) ++same;
            if (same != 1) continue;
            int inv_i[5], rel[5];
            for (int r = 0; r < 5; ++r) inv_i[td.perms[i][r]] = r;
            for (int r = 0; r < 5; ++r) rel[r] = inv_i[td.perms[j][r]];
            bool is_inv = true;
            int fix = -1;
            for (int r = 0; r < 5; ++r) {
                if (rel[rel[r]] != r) is_inv = false;
                if (rel[r] == r) fix = r;
            }
            TransData::PairInfo pi{};
            pi.i = i;
            pi.j = j;
            pi.is_inv221 = is_inv && (fix >= 0);
            if (pi.is_inv221) {
                vector<pair<int, int>> pairs2;
                bool seen[5] = {};
                seen[fix] = true;
                for (int r = 0; r < 5; ++r) {
                    if (!seen[r]) {
                        seen[r] = seen[rel[r]] = true;
                        pairs2.push_back({r, rel[r]});
                    }
                }
                pi.ro[0] = pairs2[0].first;
                pi.ro[1] = pairs2[1].first;
                pi.ro[2] = fix;
                pi.ro[3] = pairs2[1].second;
                pi.ro[4] = pairs2[0].second;
            }
            td.inter1.push_back(pi);
        }
    }
    td.latins = build_latins8();
    return td;
}

struct HitRecord {
    int vp[5], vm[5], sign;
    i64 np, nm, d;
    i128 S2;
    int dist;
    int score; // 22, 23, 24
    int s1_matches, s2_matches;
    bool is_inv221;
    double rel_gap;
    vector<int> in_latin;
    vector<int> in_upi;
    array<array<i128, 5>, 5> Z;
};

struct SearchStats {
    int H = 0;
    i64 canon_vectors = 0;
    i64 buckets = 0;
    i64 matched_bucket_pairs = 0;
    i64 full_b_built = 0;
    i64 pairs_in_buckets = 0;
    i64 dot_evals = 0;
    i64 orth_pairs = 0;
    i64 matrices_checked = 0; // 2 * orth_pairs (both +/- J_P)
    i64 s1_d1_zero_hits = 0;
    i64 s2_d0_hits = 0;
    i64 s2_d1_hits = 0;
    i64 exact_24_total = 0;      // across all dist <= 25 (221-pairs)
    i64 exact_24_d25 = 0;
    i64 exact_24_non221 = 0;
    i64 exact_23_d25_type1 = 0;  // 11/12 S1, 12/12 S2
    i64 exact_23_d25_type2 = 0;  // 12/12 S1, 11/12 S2
    i64 exact_22_d25 = 0;
    int max_score_d25 = 0;
    i128 max_S2_reached = 0;
    i128 max_S2_d25 = 0;
    double best22_d25_rel_gap = 1e9;
    bool has_best22_d25 = false;
    HitRecord best22_d25;
    vector<HitRecord> d25_23_or_24_hits;
    vector<HitRecord> all_24_samples; // track Latin / U_pi membership summary
    vector<HitRecord> strict_upi_samples;
    array<int, 8> latin_24_counts{};
    array<int, 8> latin_24_d5_counts{};
    int strict_upi_24_count = 0;
    int nondeg_24_count = 0;
    unordered_map<int, int> upi_24_counts;
    unordered_map<int, int> strict_upi_24_counts;
    double enum_sec = 0.0;
    double search_sec = 0.0;
};

static string grid_json(const array<array<i128, 5>, 5>& Z) {
    ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << "[";
        for (int c = 0; c < 5; ++c) {
            oss << i128_to_str(Z[r][c]);
            if (c < 4) oss << ", ";
        }
        oss << "]";
        if (r < 4) oss << ", ";
    }
    oss << "]";
    return oss.str();
}

static void eval_orth_pair(
    const Vec5& vp, const Vec5& vm,
    const TransData& td,
    SearchStats& stats,
    bool collect_all_24_details
) {
    i64 np = vp.norm2, nm = vm.norm2;
    i64 prod = 5 * np * nm;
    i64 d = (i64)llround(sqrt((double)prod));
    while (d * d < prod) ++d;
    while (d * d > prod) --d;
    assert(d * d == prod);

    i64 L = lcm64(lcm64(np, nm), d);
    i64 fa = L / np;
    i64 fb = L / nm;
    i64 fd = L / d;
    auto MP = build_MP(vp.v, vm.v);

    for (int sign : {1, -1}) {
        stats.matrices_checked++;
        i128 X[5][5];
        i128 g = 0;
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                i128 val = (i128)fa * vp.v[i] * vp.v[j]
                         - (i128)fb * vm.v[i] * vm.v[j]
                         + (i128)(sign * fd) * MP[i][j];
                X[i][j] = val;
                g = gcd128(g, val);
            }
        }
        if (g > 1) {
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j)
                    X[i][j] /= g;
        }

        i128 X2[5][5];
        i128 flat[25];
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                X2[i][j] = X[i][j] * X[i][j];
                flat[i * 5 + j] = X[i][j];
            }
        }
        i128 S2 = X2[0][0] + X2[0][1] + X2[0][2] + X2[0][3] + X2[0][4];
        if (S2 > stats.max_S2_reached) stats.max_S2_reached = S2;

        sort(flat, flat + 25);
        int dist = 1;
        for (int k = 1; k < 25; ++k) if (flat[k] != flat[k - 1]) ++dist;
        bool d25 = (dist == 25);
        if (d25 && S2 > stats.max_S2_d25) stats.max_S2_d25 = S2;

        // Fast check all 120 transversals: s1 and s2
        i128 s1_val[120], s2_val[120];
        bool s1_ok[120], s2_ok[120];
        for (int k = 0; k < 120; ++k) {
            const auto& p = td.perms[k];
            i128 s1 = X[0][p[0]] + X[1][p[1]] + X[2][p[2]] + X[3][p[3]] + X[4][p[4]];
            i128 s2 = X2[0][p[0]] + X2[1][p[1]] + X2[2][p[2]] + X2[3][p[3]] + X2[4][p[4]];
            s1_val[k] = s1;
            s2_val[k] = s2;
            s1_ok[k] = (s1 == 0);
            s2_ok[k] = (s2 == S2);
        }

        // Note: perms[0] is identity {0,1,2,3,4} -> D0
        if (s2_ok[0]) stats.s2_d0_hits++;
        // Anti-diagonal is {4,3,2,1,0} -> perms[119]
        if (s1_ok[119]) stats.s1_d1_zero_hits++;
        if (s2_ok[119]) stats.s2_d1_hits++;

        // Scan 2,700 1-intersecting pairs
        for (const auto& pr : td.inter1) {
            int i = pr.i, j = pr.j;
            int n_s1 = (int)s1_ok[i] + (int)s1_ok[j];
            int n_s2 = (int)s2_ok[i] + (int)s2_ok[j];
            int sc = 20 + n_s1 + n_s2;
            if (d25 && sc > stats.max_score_d25) stats.max_score_d25 = sc;

            if (!pr.is_inv221) {
                if (sc == 24) stats.exact_24_non221++;
                if (d25 && sc >= 23) {
                    HitRecord hr{};
                    for (int t = 0; t < 5; ++t) { hr.vp[t] = vp.v[t]; hr.vm[t] = vm.v[t]; }
                    hr.sign = sign; hr.np = np; hr.nm = nm; hr.d = d; hr.S2 = S2;
                    hr.dist = dist; hr.score = sc; hr.s1_matches = 10 + n_s1; hr.s2_matches = 10 + n_s2;
                    hr.is_inv221 = false; hr.rel_gap = 0.0;
                    for (int r = 0; r < 5; ++r)
                        for (int c = 0; c < 5; ++c)
                            hr.Z[r][c] = X[r][td.perms[i][c]];
                    stats.d25_23_or_24_hits.push_back(hr);
                }
                continue;
            }

            if (sc == 24) {
                stats.exact_24_total++;
                array<array<i128, 5>, 5> Z{};
                for (int r = 0; r < 5; ++r)
                    for (int c = 0; c < 5; ++c)
                        Z[r][c] = X[pr.ro[r]][td.perms[i][pr.ro[c]]];

                vector<int> in_lat, in_upi;
                for (int li = 0; li < 8; ++li) {
                    if (is_in_latin(Z, td.latins[li])) {
                        in_lat.push_back(li);
                        stats.latin_24_counts[li]++;
                        if (dist == 5) stats.latin_24_d5_counts[li]++;
                    }
                }
                for (int px = 0; px < 120; ++px) {
                    if (is_in_upi(Z, td.perms[px])) {
                        in_upi.push_back(px);
                        stats.upi_24_counts[px]++;
                    }
                }
                if (in_lat.empty() && !in_upi.empty()) {
                    stats.strict_upi_24_count++;
                    for (int px : in_upi) stats.strict_upi_24_counts[px]++;
                    if (stats.strict_upi_samples.size() < 20) {
                        HitRecord hr{};
                        for (int t = 0; t < 5; ++t) { hr.vp[t] = vp.v[t]; hr.vm[t] = vm.v[t]; }
                        hr.sign = sign; hr.np = np; hr.nm = nm; hr.d = d; hr.S2 = S2;
                        hr.dist = dist; hr.score = 24; hr.s1_matches = 12; hr.s2_matches = 12;
                        hr.is_inv221 = true; hr.rel_gap = 0.0;
                        hr.in_latin = in_lat; hr.in_upi = in_upi; hr.Z = Z;
                        stats.strict_upi_samples.push_back(hr);
                    }
                }
                if (in_lat.empty() && in_upi.empty()) stats.nondeg_24_count++;
                if (d25) stats.exact_24_d25++;

                if (d25 || (collect_all_24_details && stats.all_24_samples.size() < 200)) {
                    HitRecord hr{};
                    for (int t = 0; t < 5; ++t) { hr.vp[t] = vp.v[t]; hr.vm[t] = vm.v[t]; }
                    hr.sign = sign; hr.np = np; hr.nm = nm; hr.d = d; hr.S2 = S2;
                    hr.dist = dist; hr.score = 24; hr.s1_matches = 12; hr.s2_matches = 12;
                    hr.is_inv221 = true; hr.rel_gap = 0.0;
                    hr.in_latin = in_lat; hr.in_upi = in_upi; hr.Z = Z;
                    if (d25) stats.d25_23_or_24_hits.push_back(hr);
                    if (collect_all_24_details) stats.all_24_samples.push_back(hr);
                }
            } else if (d25 && sc == 23) {
                if (n_s1 == 1 && n_s2 == 2) stats.exact_23_d25_type1++;
                else stats.exact_23_d25_type2++;
                HitRecord hr{};
                for (int t = 0; t < 5; ++t) { hr.vp[t] = vp.v[t]; hr.vm[t] = vm.v[t]; }
                hr.sign = sign; hr.np = np; hr.nm = nm; hr.d = d; hr.S2 = S2;
                hr.dist = dist; hr.score = 23; hr.s1_matches = 10 + n_s1; hr.s2_matches = 10 + n_s2;
                hr.is_inv221 = true;
                hr.rel_gap = (fabs((double)(s2_val[i] - S2)) + fabs((double)(s2_val[j] - S2))) / (double)S2;
                for (int r = 0; r < 5; ++r)
                    for (int c = 0; c < 5; ++c)
                        hr.Z[r][c] = X[pr.ro[r]][td.perms[i][pr.ro[c]]];
                stats.d25_23_or_24_hits.push_back(hr);
            } else if (d25 && sc == 22 && n_s1 == 2) {
                stats.exact_22_d25++;
                double g1 = fabs((double)(s2_val[i] - S2)) / (double)S2;
                double g2 = fabs((double)(s2_val[j] - S2)) / (double)S2;
                double rg = g1 + g2;
                if (rg < stats.best22_d25_rel_gap) {
                    stats.best22_d25_rel_gap = rg;
                    stats.has_best22_d25 = true;
                    HitRecord& hr = stats.best22_d25;
                    for (int t = 0; t < 5; ++t) { hr.vp[t] = vp.v[t]; hr.vm[t] = vm.v[t]; }
                    hr.sign = sign; hr.np = np; hr.nm = nm; hr.d = d; hr.S2 = S2;
                    hr.dist = dist; hr.score = 22; hr.s1_matches = 12; hr.s2_matches = 10;
                    hr.is_inv221 = true; hr.rel_gap = rg;
                    for (int r = 0; r < 5; ++r)
                        for (int c = 0; c < 5; ++c)
                            hr.Z[r][c] = X[pr.ro[r]][td.perms[i][pr.ro[c]]];
                }
            }
        }
    }
}

static SearchStats run_search(int H, const TransData& td, bool collect_all_24_details) {
    SearchStats stats;
    stats.H = H;
    auto t0 = chrono::steady_clock::now();

    unordered_map<int, vector<Vec5>> canon_by_sqf;
    for (int v0 = -H; v0 <= 0; ++v0) {
        for (int v1 = v0; v1 <= H; ++v1) {
            for (int v2 = v1; v2 <= H; ++v2) {
                for (int v3 = v2; v3 <= H; ++v3) {
                    int v4 = -(v0 + v1 + v2 + v3);
                    if (v4 < v3) break;
                    if (v4 > H) continue;
                    int n2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4;
                    if (n2 == 0) continue;
                    // Canonicalize +/-1: require (v0,v1,v2,v3,v4) <= (-v4,-v3,-v2,-v1,-v0)
                    int u[5] = {v0, v1, v2, v3, v4};
                    int w[5] = {-v4, -v3, -v2, -v1, -v0};
                    bool ok_sign = true;
                    for (int k = 0; k < 5; ++k) {
                        if (u[k] < w[k]) { ok_sign = true; break; }
                        if (u[k] > w[k]) { ok_sign = false; break; }
                    }
                    if (!ok_sign) continue;
                    int g = gcd(gcd(abs(v0), abs(v1)), gcd(abs(v2), gcd(abs(v3), abs(v4))));
                    if (g != 1) continue;
                    int s = sqfree(n2);
                    canon_by_sqf[s].push_back({{v0, v1, v2, v3, v4}, n2});
                    stats.canon_vectors++;
                }
            }
        }
    }
    stats.buckets = (i64)canon_by_sqf.size();
    auto t1 = chrono::steady_clock::now();
    stats.enum_sec = chrono::duration<double>(t1 - t0).count();

    auto expand_full = [](const vector<Vec5>& canon_list) {
        vector<Vec5> full;
        full.reserve(canon_list.size() * 60);
        for (const auto& c : canon_list) {
            array<int, 5> p = {c.v[0], c.v[1], c.v[2], c.v[3], c.v[4]};
            bool self_neg = (p[0] == -p[4] && p[1] == -p[3] && p[2] == 0);
            array<int, 5> cur = p;
            sort(cur.begin(), cur.end());
            do {
                int fnz = 0;
                for (int x : cur) if (x != 0) { fnz = x; break; }
                if (fnz > 0) full.push_back({{cur[0], cur[1], cur[2], cur[3], cur[4]}, c.norm2});
            } while (next_permutation(cur.begin(), cur.end()));
            if (!self_neg) {
                array<int, 5> neg = {-p[4], -p[3], -p[2], -p[1], -p[0]};
                sort(neg.begin(), neg.end());
                do {
                    int fnz = 0;
                    for (int x : neg) if (x != 0) { fnz = x; break; }
                    if (fnz > 0) full.push_back({{neg[0], neg[1], neg[2], neg[3], neg[4]}, c.norm2});
                } while (next_permutation(neg.begin(), neg.end()));
            }
        }
        return full;
    };

    int code_m2[1296][5], code_m3[1296][5];
    for (int c = 0; c < 1296; ++c) {
        int m2 = c / 81;
        int m3 = c % 81;
        int s2 = 0, s3 = 0;
        for (int k = 0; k < 4; ++k) {
            code_m2[c][k] = (m2 >> k) & 1;
            s2 ^= code_m2[c][k];
            code_m3[c][k] = m3 % 3;
            s3 += code_m3[c][k];
            m3 /= 3;
        }
        code_m2[c][4] = s2;
        code_m3[c][4] = (3 - (s3 % 3)) % 3;
    }

    vector<uint8_t> hit_mask;
    for (const auto& kv : canon_by_sqf) {
        int s_p = kv.first;
        if (s_p % 5 == 0) continue;
        auto it2 = canon_by_sqf.find(5 * s_p);
        if (it2 == canon_by_sqf.end()) continue;
        stats.matched_bucket_pairs++;

        // Put smaller list in A_canon, expand larger list into B_full?
        // Actually expanding the smaller canonical list produces fewer full vectors!
        // Note: swapping v_+ <-> v_- just negates Q (since Q(v_-, v_+, +/-) = -Q(v_+, v_-, -/+)).
        const vector<Vec5>* A_canon;
        vector<Vec5> B_full;
        if (kv.second.size() <= it2->second.size()) {
            A_canon = &(it2->second);
            B_full = expand_full(kv.second);
        } else {
            A_canon = &(kv.second);
            B_full = expand_full(it2->second);
        }
        int nb_cnt = (int)B_full.size();
        stats.full_b_built += nb_cnt;
        stats.pairs_in_buckets += (i64)A_canon->size() * nb_cnt;

        if (nb_cnt >= 4096) {
            vector<int> counts(1296, 0), offsets(1297, 0), b_codes(nb_cnt);
            for (int j = 0; j < nb_cnt; ++j) {
                int c = mod6_code(B_full[j].v);
                b_codes[j] = c;
                counts[c]++;
            }
            for (int c = 0; c < 1296; ++c) offsets[c + 1] = offsets[c] + counts[c];
            vector<Vec5> B_sorted(nb_cnt);
            vector<int> cur_pos = offsets;
            for (int j = 0; j < nb_cnt; ++j) B_sorted[cur_pos[b_codes[j]]++] = B_full[j];
            B_full.swap(B_sorted);

            vector<int> b0(nb_cnt), b1(nb_cnt), b2(nb_cnt), b3(nb_cnt), b4(nb_cnt);
            for (int j = 0; j < nb_cnt; ++j) {
                b0[j] = B_full[j].v[0]; b1[j] = B_full[j].v[1]; b2[j] = B_full[j].v[2];
                b3[j] = B_full[j].v[3]; b4[j] = B_full[j].v[4];
            }

            for (const auto& vp : *A_canon) {
                int a0 = vp.v[0], a1 = vp.v[1], a2 = vp.v[2], a3 = vp.v[3], a4 = vp.v[4];
                int am2[5], am3[5];
                for (int k = 0; k < 5; ++k) { am2[k] = vp.v[k] & 1; am3[k] = mod3_pos(vp.v[k]); }
                for (int c = 0; c < 1296; ++c) {
                    int len = offsets[c + 1] - offsets[c];
                    if (len == 0) continue;
                    int d2_mod = (am2[0]&code_m2[c][0]) ^ (am2[1]&code_m2[c][1]) ^ (am2[2]&code_m2[c][2])
                               ^ (am2[3]&code_m2[c][3]) ^ (am2[4]&code_m2[c][4]);
                    if (d2_mod) continue;
                    int d3_mod = am3[0]*code_m3[c][0] + am3[1]*code_m3[c][1] + am3[2]*code_m3[c][2]
                               + am3[3]*code_m3[c][3] + am3[4]*code_m3[c][4];
                    if (d3_mod % 3 != 0) continue;

                    int start = offsets[c];
                    stats.dot_evals += len;
                    if ((int)hit_mask.size() < len) hit_mask.resize(len);
                    const int *pb0 = b0.data() + start, *pb1 = b1.data() + start, *pb2 = b2.data() + start,
                              *pb3 = b3.data() + start, *pb4 = b4.data() + start;
                    int any_hit = 0;
                    for (int k = 0; k < len; ++k) {
                        uint8_t z = (uint8_t)((a0 * pb0[k] + a1 * pb1[k] + a2 * pb2[k] + a3 * pb3[k] + a4 * pb4[k]) == 0);
                        hit_mask[k] = z;
                        any_hit |= z;
                    }
                    if (!any_hit) continue;
                    for (int k = 0; k < len; ++k) {
                        if (!hit_mask[k]) continue;
                        stats.orth_pairs++;
                        eval_orth_pair(vp, B_full[start + k], td, stats, collect_all_24_details);
                    }
                }
            }
        } else {
            vector<int> b0(nb_cnt), b1(nb_cnt), b2(nb_cnt), b3(nb_cnt), b4(nb_cnt);
            for (int j = 0; j < nb_cnt; ++j) {
                b0[j] = B_full[j].v[0]; b1[j] = B_full[j].v[1]; b2[j] = B_full[j].v[2];
                b3[j] = B_full[j].v[3]; b4[j] = B_full[j].v[4];
            }
            if ((int)hit_mask.size() < nb_cnt) hit_mask.resize(nb_cnt);
            for (const auto& vp : *A_canon) {
                int a0 = vp.v[0], a1 = vp.v[1], a2 = vp.v[2], a3 = vp.v[3], a4 = vp.v[4];
                stats.dot_evals += nb_cnt;
                int any_hit = 0;
                for (int j = 0; j < nb_cnt; ++j) {
                    uint8_t z = (uint8_t)((a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j] + a4 * b4[j]) == 0);
                    hit_mask[j] = z;
                    any_hit |= z;
                }
                if (!any_hit) continue;
                for (int j = 0; j < nb_cnt; ++j) {
                    if (!hit_mask[j]) continue;
                    stats.orth_pairs++;
                    eval_orth_pair(vp, B_full[j], td, stats, collect_all_24_details);
                }
            }
        }
    }
    auto t2 = chrono::steady_clock::now();
    stats.search_sec = chrono::duration<double>(t2 - t1).count();
    return stats;
}

static void verify_matrix_identities(const int vp[5], const int vm[5]) {
    i64 np = 0, nm = 0, dot = 0, sp = 0, sm = 0;
    for (int i = 0; i < 5; ++i) {
        np += (i64)vp[i] * vp[i];
        nm += (i64)vm[i] * vm[i];
        dot += (i64)vp[i] * vm[i];
        sp += vp[i];
        sm += vm[i];
    }
    assert(sp == 0 && sm == 0 && dot == 0 && np > 0 && nm > 0);
    i64 prod = 5 * np * nm;
    i64 d = (i64)llround(sqrt((double)prod));
    assert(d * d == prod);

    // Check M_P[i][j] == det(1, vp, vm, e_j, e_i) directly via 5x5 determinant
    auto MP = build_MP(vp, vm);
    i64 ones[5] = {1, 1, 1, 1, 1};
    i64 vp64[5], vm64[5];
    for (int i = 0; i < 5; ++i) { vp64[i] = vp[i]; vm64[i] = vm[i]; }
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            i64 ej[5] = {}, ei[5] = {};
            ej[j] = 1; ei[i] = 1;
            i64 det_val = det5_cols(ones, vp64, vm64, ej, ei);
            assert(MP[i][j] == det_val);
        }
    }

    // Exact integer identities using common denominator D = 5 * np * nm * d = d^3 / ? Wait:
    // Use D = lcm(5, lcm(np, nm), d)
    i64 D = lcm64(5, lcm64(lcm64(np, nm), d));
    i128 P_plus[5][5], P_minus[5][5], J5[5][5], I5[5][5], JP[5][5], Pi_perp[5][5];
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            P_plus[i][j] = (i128)(D / np) * vp[i] * vp[j];
            P_minus[i][j] = (i128)(D / nm) * vm[i] * vm[j];
            J5[i][j] = D / 5;
            I5[i][j] = (i == j) ? D : 0;
            JP[i][j] = (i128)(D / d) * MP[i][j];
            Pi_perp[i][j] = I5[i][j] - J5[i][j];
        }
    }

    // 1. J_P^T = -J_P, J_P * 1 = 0, J_P * v_+ = 0, J_P * v_- = 0
    for (int i = 0; i < 5; ++i) {
        i128 s1 = 0, svp = 0, svm = 0;
        for (int j = 0; j < 5; ++j) {
            assert(JP[i][j] == -JP[j][i]);
            s1 += JP[i][j];
            svp += JP[i][j] * vp[j];
            svm += JP[i][j] * vm[j];
        }
        assert(s1 == 0 && svp == 0 && svm == 0);
    }

    // 2. J_P^2 = -(I_5 - 1/5 J_5 - P_+ - P_-) -> scaled by D^2:
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            i128 jp2 = 0;
            for (int k = 0; k < 5; ++k) jp2 += JP[i][k] * JP[k][j];
            i128 rhs = -(i128)D * (Pi_perp[i][j] - P_plus[i][j] - P_minus[i][j]);
            assert(jp2 == rhs);
        }
    }

    // 3. For both signs +/- J_P: Q Q^T = I_5 - 1/5 J_5, Tr(Q) = 0, Q^2 != I_5 - 1/5 J_5, Q^4 = I_5 - 1/5 J_5, (1/5 J_5 + Q)^4 = I_5
    for (int sign : {1, -1}) {
        i128 Q[5][5], Qtilde[5][5];
        i128 trQ = 0;
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                Q[i][j] = P_plus[i][j] - P_minus[i][j] + sign * JP[i][j];
                Qtilde[i][j] = J5[i][j] + Q[i][j];
            }
            trQ += Q[i][i];
        }
        assert(trQ == 0);

        i128 QQT[5][5]{}, Q2[5][5]{}, Qtilde2[5][5]{};
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                for (int k = 0; k < 5; ++k) {
                    QQT[i][j] += Q[i][k] * Q[j][k];
                    Q2[i][j] += Q[i][k] * Q[k][j];
                    Qtilde2[i][j] += Qtilde[i][k] * Qtilde[k][j];
                }
                assert(QQT[i][j] == (i128)D * Pi_perp[i][j]);
            }
        }
        // Check Q^2 != Pi_perp (order 4, not order 2)
        bool is_q2_id = true;
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j)
                if (Q2[i][j] != (i128)D * Pi_perp[i][j]) is_q2_id = false;
        assert(!is_q2_id);

        // Check Q^4 = (I_5 - 1/5 J_5) and Qtilde^4 = I_5
        // Normalize Q2 by D (note Q2 entries are multiples of D because eigenvalues are +/-1, +/-i -> Q2 = 2P_+ + 2P_- - Pi_perp)
        i128 Q2n[5][5], Qt2n[5][5];
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                assert(Q2[i][j] % D == 0);
                assert(Qtilde2[i][j] % D == 0);
                Q2n[i][j] = Q2[i][j] / D;
                Qt2n[i][j] = Qtilde2[i][j] / D;
            }
        }
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                i128 q4 = 0, qt4 = 0;
                for (int k = 0; k < 5; ++k) {
                    q4 += Q2n[i][k] * Q2n[k][j];
                    qt4 += Qt2n[i][k] * Qt2n[k][j];
                }
                assert(q4 == (i128)D * Pi_perp[i][j]);
                assert(qt4 == (i128)D * I5[i][j]);
            }
        }
    }
}

static bool run_self_test(const TransData& td) {
    cout << "Running --self-test...\n";
    // 1. Verify exact matrix identities on several sample pairs
    const int test_pairs[3][2][5] = {
        {{-1, -1, 0, 1, 1}, {1, 1, -4, 1, 1}},
        {{1, 1, -4, -9, 11}, {-5, 1, 4, -1, 1}},
        {{-59, -12, 1, 15, 55}, {11, -44, 1, 41, -9}},
    };
    for (int t = 0; t < 3; ++t) {
        verify_matrix_identities(test_pairs[t][0], test_pairs[t][1]);
    }
    cout << "  [OK] Exact J_P and Q matrix identities verified on 3 sample pairs.\n";

    // 2. Verify recovery of Latin_{2,4,5,7} (including dist=5) and U_{44}, U_{75} O^- solutions!
    // Check at H=15 (should find dist=5 Latin_{2,4,5,7} since (1,1,-4,-9,11) has H=11) and check up to H=30 for U44/U75 if needed.
    auto s15 = run_search(15, td, false);
    int lat_d5_idx[4] = {2, 4, 5, 7};
    bool got_lat_d5[4] = {};
    for (int k = 0; k < 4; ++k) got_lat_d5[k] = (s15.latin_24_d5_counts[lat_d5_idx[k]] > 0);
    for (int k = 0; k < 4; ++k) assert(got_lat_d5[k]);

    // 3. Verify recovery of strict U_{44} and U_{75} O^- solutions
    Vec5 vp_u{{-32, 1, 3, 11, 17}, 32*32 + 1*1 + 3*3 + 11*11 + 17*17};
    Vec5 vm_u{{16, -29, -49, 61, 1}, 16*16 + 29*29 + 49*49 + 61*61 + 1*1};
    verify_matrix_identities(vp_u.v, vm_u.v);
    SearchStats su;
    eval_orth_pair(vp_u, vm_u, td, su, false);
    bool got_u44 = (su.strict_upi_24_counts.count(44) > 0);
    bool got_u75 = (su.strict_upi_24_counts.count(75) > 0);
    cout << "  [H=15] exact_24_total=" << s15.exact_24_total
         << " latin_d5={" << got_lat_d5[0] << "," << got_lat_d5[1] << "," << got_lat_d5[2] << "," << got_lat_d5[3] << "}"
         << " [U_44/75 witness] strict_U44=" << got_u44 << " strict_U75=" << got_u75 << "\n";
    assert(got_u44 && got_u75);
    cout << "SELF_TEST_PASS\n";
    return true;
}

int main(int argc, char** argv) {
    int H = 30;
    bool self_test = false;
    string out_json;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--self-test") self_test = true;
        else if (arg == "--H" && i + 1 < argc) H = stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    auto td = build_trans_data();
    if (self_test) {
        run_self_test(td);
        return 0;
    }

    auto stats = run_search(H, td, true);
    cout << "H=" << stats.H
         << " canon_vecs=" << stats.canon_vectors
         << " buckets=" << stats.buckets
         << " matched_bucket_pairs=" << stats.matched_bucket_pairs
         << " pairs_in_buckets=" << stats.pairs_in_buckets
         << " dot_evals=" << stats.dot_evals
         << " orth_pairs=" << stats.orth_pairs
         << " matrices_checked=" << stats.matrices_checked << "\n";
    cout << "s1_d1_zero=" << stats.s1_d1_zero_hits
         << " s2_d0=" << stats.s2_d0_hits
         << " s2_d1=" << stats.s2_d1_hits
         << " exact_24_total=" << stats.exact_24_total
         << " exact_24_d25=" << stats.exact_24_d25
         << " exact_24_non221=" << stats.exact_24_non221 << "\n";
    cout << "d25: max_score=" << stats.max_score_d25
         << " hits_23_type1=" << stats.exact_23_d25_type1
         << " hits_23_type2=" << stats.exact_23_d25_type2
         << " hits_22=" << stats.exact_22_d25
         << " best22_rel_gap=" << setprecision(8) << stats.best22_d25_rel_gap
         << " max_S2=" << i128_to_str(stats.max_S2_reached)
         << " max_S2_d25=" << i128_to_str(stats.max_S2_d25) << "\n";
    cout << "24/24 membership: Latin_0..7=[";
    for (int li = 0; li < 8; ++li) cout << stats.latin_24_counts[li] << (li < 7 ? "," : "");
    cout << "] Latin_d5=[";
    for (int li = 0; li < 8; ++li) cout << stats.latin_24_d5_counts[li] << (li < 7 ? "," : "");
    cout << "] strict_Upi=" << stats.strict_upi_24_count
         << " nondeg=" << stats.nondeg_24_count << "\n";
    cout << "strict Upi 24/24 nonzero counts:";
    for (const auto& kv : stats.strict_upi_24_counts) cout << " U_" << kv.first << ":" << kv.second;
    cout << "\n";
    for (const auto& hr : stats.strict_upi_samples) {
        cout << "  strict_Upi sample: dist=" << hr.dist << " S2=" << i128_to_str(hr.S2)
             << " vp=[" << hr.vp[0] << "," << hr.vp[1] << "," << hr.vp[2] << "," << hr.vp[3] << "," << hr.vp[4] << "]"
             << " vm=[" << hr.vm[0] << "," << hr.vm[1] << "," << hr.vm[2] << "," << hr.vm[3] << "," << hr.vm[4] << "]"
             << " sign=" << hr.sign << " upi=[";
        for (size_t k = 0; k < hr.in_upi.size(); ++k) cout << hr.in_upi[k] << (k + 1 < hr.in_upi.size() ? "," : "");
        cout << "]\n";
    }
    cout << "enum_sec=" << stats.enum_sec << " search_sec=" << stats.search_sec << "\n";

    if (!out_json.empty()) {
        ofstream fout(out_json);
        fout << "{\n";
        fout << "  \"H\": " << stats.H << ",\n";
        fout << "  \"canon_vectors\": " << stats.canon_vectors << ",\n";
        fout << "  \"buckets\": " << stats.buckets << ",\n";
        fout << "  \"matched_bucket_pairs\": " << stats.matched_bucket_pairs << ",\n";
        fout << "  \"full_b_built\": " << stats.full_b_built << ",\n";
        fout << "  \"pairs_in_buckets\": " << stats.pairs_in_buckets << ",\n";
        fout << "  \"dot_evals\": " << stats.dot_evals << ",\n";
        fout << "  \"orth_pairs\": " << stats.orth_pairs << ",\n";
        fout << "  \"matrices_checked\": " << stats.matrices_checked << ",\n";
        fout << "  \"s1_d1_zero_hits\": " << stats.s1_d1_zero_hits << ",\n";
        fout << "  \"s2_d0_hits\": " << stats.s2_d0_hits << ",\n";
        fout << "  \"s2_d1_hits\": " << stats.s2_d1_hits << ",\n";
        fout << "  \"exact_24_total\": " << stats.exact_24_total << ",\n";
        fout << "  \"exact_24_d25\": " << stats.exact_24_d25 << ",\n";
        fout << "  \"exact_24_non221\": " << stats.exact_24_non221 << ",\n";
        fout << "  \"exact_23_d25_type1\": " << stats.exact_23_d25_type1 << ",\n";
        fout << "  \"exact_23_d25_type2\": " << stats.exact_23_d25_type2 << ",\n";
        fout << "  \"exact_22_d25\": " << stats.exact_22_d25 << ",\n";
        fout << "  \"max_score_d25\": " << stats.max_score_d25 << ",\n";
        fout << "  \"max_S2_reached\": \"" << i128_to_str(stats.max_S2_reached) << "\",\n";
        fout << "  \"max_S2_d25\": \"" << i128_to_str(stats.max_S2_d25) << "\",\n";
        fout << "  \"best22_d25_rel_gap\": " << setprecision(10) << (stats.has_best22_d25 ? stats.best22_d25_rel_gap : -1.0) << ",\n";
        fout << "  \"latin_24_counts\": [";
        for (int li = 0; li < 8; ++li) fout << stats.latin_24_counts[li] << (li < 7 ? ", " : "");
        fout << "],\n";
        fout << "  \"latin_24_d5_counts\": [";
        for (int li = 0; li < 8; ++li) fout << stats.latin_24_d5_counts[li] << (li < 7 ? ", " : "");
        fout << "],\n";
        fout << "  \"strict_upi_24_count\": " << stats.strict_upi_24_count << ",\n";
        fout << "  \"nondeg_24_count\": " << stats.nondeg_24_count << ",\n";
        fout << "  \"strict_upi_24_counts\": {";
        bool first_su = true;
        for (const auto& kv : stats.strict_upi_24_counts) {
            if (!first_su) fout << ", ";
            first_su = false;
            fout << "\"U_" << kv.first << "\": " << kv.second;
        }
        fout << "},\n";
        fout << "  \"upi_24_counts\": {";
        bool first_u = true;
        for (const auto& kv : stats.upi_24_counts) {
            if (!first_u) fout << ", ";
            first_u = false;
            fout << "\"U_" << kv.first << "\": " << kv.second;
        }
        fout << "},\n";
        if (stats.has_best22_d25) {
            const auto& hr = stats.best22_d25;
            fout << "  \"best22_d25\": {\n";
            fout << "    \"rel_gap\": " << setprecision(10) << hr.rel_gap << ",\n";
            fout << "    \"S2\": \"" << i128_to_str(hr.S2) << "\",\n";
            fout << "    \"v_plus\": [" << hr.vp[0] << "," << hr.vp[1] << "," << hr.vp[2] << "," << hr.vp[3] << "," << hr.vp[4] << "],\n";
            fout << "    \"v_minus\": [" << hr.vm[0] << "," << hr.vm[1] << "," << hr.vm[2] << "," << hr.vm[3] << "," << hr.vm[4] << "],\n";
            fout << "    \"sign\": " << hr.sign << ",\n";
            fout << "    \"grid\": " << grid_json(hr.Z) << "\n";
            fout << "  },\n";
        } else {
            fout << "  \"best22_d25\": null,\n";
        }
        fout << "  \"d25_23_or_24_hits\": [";
        for (size_t idx = 0; idx < stats.d25_23_or_24_hits.size(); ++idx) {
            const auto& hr = stats.d25_23_or_24_hits[idx];
            fout << (idx == 0 ? "\n" : ",\n") << "    {\"score\": " << hr.score
                 << ", \"dist\": " << hr.dist
                 << ", \"S2\": \"" << i128_to_str(hr.S2) << "\""
                 << ", \"is_inv221\": " << (hr.is_inv221 ? "true" : "false")
                 << ", \"grid\": " << grid_json(hr.Z) << "}";
        }
        fout << (stats.d25_23_or_24_hits.empty() ? "],\n" : "\n  ],\n");
        fout << "  \"enum_sec\": " << stats.enum_sec << ",\n";
        fout << "  \"search_sec\": " << stats.search_sec << "\n";
        fout << "}\n";
    }
    return 0;
}
