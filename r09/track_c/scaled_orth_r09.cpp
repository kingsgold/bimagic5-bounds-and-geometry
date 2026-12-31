// Round 9 Track C: Rich-m Scaled-Orthogonal det < 0 Push for m in [15001, 25000] (S2 <= 500,000)
// Extends r07/track_c/scaled_orth_r07.cpp:
//   - MAX_X = 639, BS_WORDS = 20 (Bitset1280, suffices up to m <= 25,400, S2 <= 508,000)
//   - Exact L1-cache-tiled AVX2 _mm256_madd_epi16 batched dot-product matching
//   - Supports --top <N> (ranks all admissible squarefree m in [m_min, m_max] by exact r0_list size R)
//   - Supports --m-list <file> and --rank-only
//   - Checks all 120 transversals & 450 det < 0 (2,2,1) pairs per semi-bimagic orbit.
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using i64 = long long;
using u64 = uint64_t;

static constexpr int MAX_X = 639;   // suffices up to S2 <= 500,000 (m <= 25000, xmax <= 633)
static constexpr int BS_WORDS = 20; // 20 * 64 = 1280 >= 2*639 + 1 = 1279

struct Bitset1280 {
    u64 w[BS_WORDS];
    static inline Bitset1280 zero() { Bitset1280 b{}; return b; }
    inline void set(int pos) { w[pos >> 6] |= (1ULL << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline bool overlaps(const Bitset1280& o) const {
        u64 acc = 0;
        for (int i = 0; i < BS_WORDS; ++i) acc |= (w[i] & o.w[i]);
        return acc != 0;
    }
    inline Bitset1280 operator|(const Bitset1280& o) const {
        Bitset1280 r;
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
    Bitset1280 mask;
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
    array<int, 120> parity;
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
                tt.pair_parity[pid] = tt.parity[i];
            }
        }
    }
    return tt;
}

static void permute_to_diagonals(const int X[5][5], const TransTables& tt, int p1, int p2, int out[5][5]) {
    int inv_p2[5];
    for (int r = 0; r < 5; ++r) inv_p2[tt.perm[p2][r]] = r;
    int q[5];
    for (int r = 0; r < 5; ++r) q[r] = inv_p2[tt.perm[p1][r]];
    int rmap[5] = {};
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

static void generate_r0_list(int m, const SqTable& sq, int& xmax_out, vector<array<int, 5>>& r0_list) {
    int k = 5 * m;
    int s2 = 4 * k; // 20 * m
    int xmax = (int)std::sqrt(3.2 * k) + 1;
    int M = (int)std::sqrt((double)s2);
    if (xmax > M) xmax = M;
    xmax_out = xmax;
    r0_list.clear();

    for (int a0 = 2; a0 <= xmax; ++a0) {
        int rem1 = s2 - a0 * a0;
        double d1 = 4.0 * a0 * a0 - 16.0 * (a0 * a0 - 3.0 * rem1);
        if (d1 < 0) continue;
        double sd1 = sqrt(d1);
        int a1_lo = max(-xmax, (int)ceil((-2.0 * a0 - sd1) / 8.0) - 1);
        int a1_hi = min(a0 - 1, (int)floor((-2.0 * a0 + sd1) / 8.0) + 1);
        for (int a1 = a1_hi; a1 >= a1_lo; --a1) {
            int rem2 = rem1 - a1 * a1;
            int s2sum = a0 + a1;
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
                array<int, 5> neg = {-a4, -a3, -a2, -a1, -a0};
                if (neg < arr) continue;
                r0_list.push_back(arr);
            }
        }
    }
    sort(r0_list.begin(), r0_list.end());
}

int main(int argc, char** argv) {
    int m_min = 15001;
    int m_max = 25000;
    int top_n = 0;
    int top_offset = 0;
    bool rank_only = false;
    bool self_test = false;
    string m_list_path;
    string out_best_json;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--mmin" && i + 1 < argc) m_min = stoi(argv[++i]);
        else if (arg == "--mmax" && i + 1 < argc) m_max = stoi(argv[++i]);
        else if (arg == "--top" && i + 1 < argc) top_n = stoi(argv[++i]);
        else if (arg == "--top-offset" && i + 1 < argc) top_offset = stoi(argv[++i]);
        else if (arg == "--rank-only") rank_only = true;
        else if (arg == "--m-list" && i + 1 < argc) m_list_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_best_json = argv[++i];
        else if (arg == "--self-test") self_test = true;
    }

    if (self_test) {
        m_min = 1891;
        m_max = 1891;
    }

    vector<int> m_targets;
    if (!m_list_path.empty()) {
        ifstream fin(m_list_path);
        if (!fin) { cerr << "Failed to open m-list: " << m_list_path << "\n"; return 2; }
        int mv;
        while (fin >> mv) {
            if (is_squarefree(mv) && hasse_norm_ok(mv)) m_targets.push_back(mv);
        }
        if (m_targets.empty()) { cerr << "Empty m-list\n"; return 2; }
        m_max = max(m_max, *max_element(m_targets.begin(), m_targets.end()));
    }

    SqTable sq;
    sq.init(2 * 20 * m_max + 200);
    auto tt = build_trans_tables();
    auto t0 = chrono::steady_clock::now();

    if (m_targets.empty()) {
        if (top_n > 0 || rank_only) {
            vector<pair<size_t, int>> ranked;
            vector<array<int, 5>> tmp_r0;
            for (int m = m_min; m <= m_max; ++m) {
                if (!is_squarefree(m) || !hasse_norm_ok(m)) continue;
                int xmax = 0;
                generate_r0_list(m, sq, xmax, tmp_r0);
                ranked.push_back({tmp_r0.size(), m});
            }
            sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            cout << "RANKED admissible squarefree m in [" << m_min << "," << m_max << "]: count=" << ranked.size() << "\n";
            size_t show = min((size_t)20, ranked.size());
            for (size_t i = 0; i < show; ++i) {
                cout << "  #" << (i + 1) << " m=" << ranked[i].second << " S2=" << (20 * ranked[i].second) << " R=" << ranked[i].first << "\n";
            }
            if (rank_only) {
                if (!out_best_json.empty()) {
                    ofstream fout(out_best_json);
                    size_t lim = (top_n > 0) ? min(ranked.size(), (size_t)top_n) : ranked.size();
                    for (size_t i = 0; i < lim; ++i) fout << ranked[i].second << " " << ranked[i].first << "\n";
                }
                return 0;
            }
            size_t start_i = min((size_t)top_offset, ranked.size());
            size_t end_i = min(ranked.size(), start_i + (size_t)top_n);
            for (size_t i = start_i; i < end_i; ++i) m_targets.push_back(ranked[i].second);
        } else {
            for (int m = m_min; m <= m_max; ++m) {
                if (is_squarefree(m) && hasse_norm_ok(m)) m_targets.push_back(m);
            }
        }
    }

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

    vector<int32_t> V01, V23, V4;
    vector<int16_t> P0, P1, P2, P3, P4;
    vector<Bitset1280> r0_masks;
    vector<size_t> v_start;

    auto pack2 = [](int a, int b) -> int32_t {
        return (int32_t)(((uint32_t)(uint16_t)(int16_t)b << 16) | (uint16_t)(int16_t)a);
    };

    for (size_t m_idx = 0; m_idx < m_targets.size(); ++m_idx) {
        int m = m_targets[m_idx];
        int k = 5 * m;
        int s2 = 4 * k;
        int xmax = 0;
        vector<array<int, 5>> r0_list;
        generate_r0_list(m, sq, xmax, r0_list);
        if (xmax > MAX_X) {
            cerr << "Error: xmax=" << xmax << " exceeds MAX_X=" << MAX_X << "\n";
            return 2;
        }
        total_m_tested++;

        size_t R = r0_list.size();
        if (R < 4) continue;

        r0_masks.resize(R);
        v_start.resize(R + 1);
        V01.clear(); V23.clear(); V4.clear();
        P0.clear(); P1.clear(); P2.clear(); P3.clear(); P4.clear();
        V01.reserve(R * 240 + 16);
        V23.reserve(R * 240 + 16);
        V4.reserve(R * 240 + 16);
        P0.reserve(R * 240 + 16); P1.reserve(R * 240 + 16); P2.reserve(R * 240 + 16); P3.reserve(R * 240 + 16); P4.reserve(R * 240 + 16);

        auto push_v = [&](int v0, int v1, int v2, int v3, int v4) {
            V01.push_back(pack2(v0, v1));
            V23.push_back(pack2(v2, v3));
            V4.push_back(pack2(v4, 0));
            P0.push_back((int16_t)v0); P1.push_back((int16_t)v1); P2.push_back((int16_t)v2); P3.push_back((int16_t)v3); P4.push_back((int16_t)v4);
        };

        for (size_t ri = 0; ri < R; ++ri) {
            const auto& arr = r0_list[ri];
            Bitset1280 mk = Bitset1280::zero();
            for (int c = 0; c < 5; ++c) mk.set(arr[c] + xmax);
            r0_masks[ri] = mk;

            v_start[ri] = V01.size();
            for (int tid = 0; tid < 120; ++tid) {
                const auto& pm = tt.perm[tid];
                push_v(arr[pm[0]], arr[pm[1]], arr[pm[2]], arr[pm[3]], arr[pm[4]]);
            }
            array<int, 5> neg = {-arr[4], -arr[3], -arr[2], -arr[1], -arr[0]};
            if (neg != arr) {
                for (int tid = 0; tid < 120; ++tid) {
                    const auto& pm = tt.perm[tid];
                    push_v(neg[pm[0]], neg[pm[1]], neg[pm[2]], neg[pm[3]], neg[pm[4]]);
                }
            }
        }
        v_start[R] = V01.size();
        size_t V_tot = V01.size();
        while ((V01.size() & 7) != 0) push_v(0, 0, 0, 0, 0);

        set<array<int, 25>> seen_m;
        i64 m_semi = 0;
        const __m256i v_target = _mm256_set1_epi32(-k);

        vector<vector<Row5>> all_cands(R);
        const int32_t* q01 = V01.data();
        const int32_t* q23 = V23.data();
        const int32_t* q4  = V4.data();

        static constexpr size_t V_TILE = 2048;
        for (size_t j0 = 0; j0 < V_tot; j0 += V_TILE) {
            size_t j1 = min((V_tot + 7) & ~size_t(7), j0 + V_TILE);
            size_t r_lim = (size_t)(lower_bound(v_start.begin(), v_start.begin() + R, j1) - v_start.begin());

            for (size_t rbase = 0; rbase < r_lim; rbase += 3) {
                int bsz = (int)min((size_t)3, r_lim - rbase);

                __m256i va01_0 = _mm256_set1_epi32(pack2(r0_list[rbase][0], r0_list[rbase][1]));
                __m256i va23_0 = _mm256_set1_epi32(pack2(r0_list[rbase][2], r0_list[rbase][3]));
                __m256i va4_0  = _mm256_set1_epi32(pack2(r0_list[rbase][4], 0));

                __m256i va01_1 = (bsz > 1) ? _mm256_set1_epi32(pack2(r0_list[rbase+1][0], r0_list[rbase+1][1])) : va01_0;
                __m256i va23_1 = (bsz > 1) ? _mm256_set1_epi32(pack2(r0_list[rbase+1][2], r0_list[rbase+1][3])) : va23_0;
                __m256i va4_1  = (bsz > 1) ? _mm256_set1_epi32(pack2(r0_list[rbase+1][4], 0)) : va4_0;

                __m256i va01_2 = (bsz > 2) ? _mm256_set1_epi32(pack2(r0_list[rbase+2][0], r0_list[rbase+2][1])) : va01_0;
                __m256i va23_2 = (bsz > 2) ? _mm256_set1_epi32(pack2(r0_list[rbase+2][2], r0_list[rbase+2][3])) : va23_0;
                __m256i va4_2  = (bsz > 2) ? _mm256_set1_epi32(pack2(r0_list[rbase+2][4], 0)) : va4_0;

                size_t j_begin = max(j0, v_start[rbase] & ~size_t(7));

                auto collect_hits = [&](int b, int mask, size_t j) {
                    size_t r_idx = rbase + b;
                    size_t min_v = v_start[r_idx];
                    const Bitset1280& rmask = r0_masks[r_idx];
                    for (int lane = 0; lane < 8; ++lane) {
                        if ((mask >> (lane * 4)) & 0xF) {
                            size_t vj = j + lane;
                            if (vj < min_v || vj >= V_tot) continue;
                            Bitset1280 vmask = Bitset1280::zero();
                            vmask.set(P0[vj] + xmax);
                            vmask.set(P1[vj] + xmax);
                            vmask.set(P2[vj] + xmax);
                            vmask.set(P3[vj] + xmax);
                            vmask.set(P4[vj] + xmax);
                            if (rmask.overlaps(vmask)) continue;
                            Row5 rw;
                            rw.v[0] = P0[vj]; rw.v[1] = P1[vj]; rw.v[2] = P2[vj]; rw.v[3] = P3[vj]; rw.v[4] = P4[vj];
                            rw.mask = vmask;
                            all_cands[r_idx].push_back(rw);
                        }
                    }
                };

                if (bsz == 3) {
                    for (size_t j = j_begin; j < j1; j += 8) {
                        __m256i x01 = _mm256_loadu_si256((const __m256i*)(q01 + j));
                        __m256i x23 = _mm256_loadu_si256((const __m256i*)(q23 + j));
                        __m256i x4  = _mm256_loadu_si256((const __m256i*)(q4  + j));

                        __m256i s0 = _mm256_add_epi32(_mm256_madd_epi16(va01_0, x01), _mm256_madd_epi16(va23_0, x23));
                        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(va4_0, x4));
                        __m256i eq0 = _mm256_cmpeq_epi32(s0, v_target);

                        __m256i s1 = _mm256_add_epi32(_mm256_madd_epi16(va01_1, x01), _mm256_madd_epi16(va23_1, x23));
                        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(va4_1, x4));
                        __m256i eq1 = _mm256_cmpeq_epi32(s1, v_target);

                        __m256i s2 = _mm256_add_epi32(_mm256_madd_epi16(va01_2, x01), _mm256_madd_epi16(va23_2, x23));
                        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(va4_2, x4));
                        __m256i eq2 = _mm256_cmpeq_epi32(s2, v_target);

                        __m256i any_eq = _mm256_or_si256(eq0, _mm256_or_si256(eq1, eq2));
                        if (_mm256_movemask_epi8(any_eq)) {
                            int m0 = _mm256_movemask_epi8(eq0); if (m0) collect_hits(0, m0, j);
                            int m1 = _mm256_movemask_epi8(eq1); if (m1) collect_hits(1, m1, j);
                            int m2 = _mm256_movemask_epi8(eq2); if (m2) collect_hits(2, m2, j);
                        }
                    }
                } else {
                    for (size_t j = j_begin; j < j1; j += 8) {
                        __m256i x01 = _mm256_loadu_si256((const __m256i*)(q01 + j));
                        __m256i x23 = _mm256_loadu_si256((const __m256i*)(q23 + j));
                        __m256i x4  = _mm256_loadu_si256((const __m256i*)(q4  + j));

                        __m256i s0 = _mm256_add_epi32(_mm256_madd_epi16(va01_0, x01), _mm256_madd_epi16(va23_0, x23));
                        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(va4_0, x4));
                        int m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi32(s0, v_target));
                        if (m0) collect_hits(0, m0, j);

                        if (bsz > 1) {
                            __m256i s1 = _mm256_add_epi32(_mm256_madd_epi16(va01_1, x01), _mm256_madd_epi16(va23_1, x23));
                            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(va4_1, x4));
                            int m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi32(s1, v_target));
                            if (m1) collect_hits(1, m1, j);
                        }
                    }
                }
            }
        }

        for (size_t ri = 0; ri < R; ++ri) {
            const auto& r0_arr = r0_list[ri];
            const Bitset1280& r0_mask = r0_masks[ri];
            const vector<Row5>& fcands = all_cands[ri];
            int nc = (int)fcands.size();
            if (nc < 3) continue;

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
                    Bitset1280 used_0ij = r0_mask | fcands[i].mask | fcands[j].mask;

                    for (int w = (j >> 6); w < nwords; ++w) {
                        u64 common = ai[w] & aj[w];
                        if (w == (j >> 6)) {
                            int sh = (j & 63) + 1;
                            common = (sh >= 64) ? 0ULL : (ai[w] & aj[w] & (~0ULL << sh));
                        }
                        while (common) {
                            int bit = __builtin_ctzll(common);
                            common &= common - 1;
                            int l = (w << 6) + bit;

                            if (fcands[l].mask.overlaps(used_0ij)) continue;
                            Bitset1280 used_0ijl = used_0ij | fcands[l].mask;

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

                            for (int pid = 0; pid < (int)tt.pairs_221.size(); ++pid) {
                                if (tt.pair_parity[pid] * sgn_base > 0) continue;
                                int p1_idx = tt.pairs_221[pid].first;
                                int p2_idx = tt.pairs_221[pid].second;
                                int s1_ok = (t_s1[p1_idx] == 0) + (t_s1[p2_idx] == 0);
                                int s2_ok = (t_s2[p1_idx] == s2) + (t_s2[p2_idx] == s2);
                                int extra = s1_ok + s2_ok;

                                if (extra == 4) {
                                    hits_24++;
                                    int Xp[5][5];
                                    permute_to_diagonals(X, tt, p1_idx, p2_idx, Xp);
                                    cout << "HIT_24_24 m=" << m << " k=" << k << " S2=" << s2
                                         << " grid=" << grid_json(Xp) << "\n";
                                    cout.flush();
                                } else if (extra == 3) {
                                    if (s1_ok == 2) hits_23_t1++;
                                    else hits_23_t2++;
                                    int Xp[5][5];
                                    permute_to_diagonals(X, tt, p1_idx, p2_idx, Xp);
                                    cout << "HIT_23_24 type=" << (s1_ok == 2 ? 1 : 2)
                                         << " m=" << m << " k=" << k << " S2=" << s2
                                         << " grid=" << grid_json(Xp) << "\n";
                                    cout.flush();
                                } else if (s1_ok == 2) {
                                    hits_22++;
                                    int gap = abs(t_s2[p1_idx] - s2) + abs(t_s2[p2_idx] - s2);
                                    double rel = (double)gap / (double)s2;
                                    if (rel < best_rel_gap) {
                                        best_rel_gap = rel;
                                        best_s2 = s2;
                                        best_m = m;
                                        best_gap = gap;
                                        permute_to_diagonals(X, tt, p1_idx, p2_idx, best_X);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (m_semi > 0 && (self_test || top_n > 0 || !m_list_path.empty() || m % 200 < 5 || m_semi >= 400)) {
            cout << "M m=" << m << " k=" << k << " S2=" << s2 << " R=" << R << " semi_orbits=" << m_semi << "\n";
        }
    }

    auto t1 = chrono::steady_clock::now();
    double sec = chrono::duration<double>(t1 - t0).count();
    cout << "DONE m_tested=" << total_m_tested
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
        bool ok = (det_pos_tr0_violations == 0 && total_semi_orbits == 454 && hits_22 == 2 && best_gap == 1952);
        cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }
    return 0;
}
