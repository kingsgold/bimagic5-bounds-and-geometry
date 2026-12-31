// Round 11 Track A: Exact p-adic exhaustive BFS + DFS witness finder for V_{rk3}(Q_p) \ (Latin_8 U Union_{120} U_pi)
// Supports p in {2, 3, 5, 7}. Uses __int128 exact arithmetic mod p^k and linearized F_p Hensel step.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <unordered_set>
#include <vector>

static int B14[14][25];
static int L_INV[14][25];
static int LINES[12][5];
static int LATINS[8][25];
static int S5[120][5];
static int D4_PERMS[8][25];

static void init_d4() {
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 5; ++c) {
            int k = r * 5 + c;
            D4_PERMS[0][k] = r * 5 + c;
            D4_PERMS[1][k] = c * 5 + (4 - r);
            D4_PERMS[2][k] = (4 - r) * 5 + (4 - c);
            D4_PERMS[3][k] = (4 - c) * 5 + r;
            D4_PERMS[4][k] = c * 5 + r;
            D4_PERMS[5][k] = (4 - r) * 5 + c;
            D4_PERMS[6][k] = r * 5 + (4 - c);
            D4_PERMS[7][k] = (4 - c) * 5 + (4 - r);
        }
    }
}

using Vec14 = std::array<int64_t, 14>;
using Vec25 = std::array<int64_t, 25>;

static Vec25 u_to_X(const Vec14& u, int64_t mod) {
    Vec25 X{};
    for (int k = 0; k < 25; ++k) {
        int64_t s = 0;
        for (int a = 0; a < 14; ++a) s += u[a] * B14[a][k];
        s %= mod;
        if (s < 0) s += mod;
        X[k] = s;
    }
    return X;
}

static Vec14 X_to_u(const Vec25& X, int64_t mod) {
    Vec14 u{};
    for (int a = 0; a < 14; ++a) {
        int64_t s = 0;
        for (int k = 0; k < 25; ++k) s += L_INV[a][k] * X[k];
        s %= mod;
        if (s < 0) s += mod;
        u[a] = s;
    }
    return u;
}

static Vec25 canon_X(const Vec25& X, int64_t mod) {
    Vec25 best{};
    bool first = true;
    for (int d = 0; d < 8; ++d) {
        for (int sgn : {1, -1}) {
            Vec25 cur;
            for (int k = 0; k < 25; ++k) {
                int64_t v = sgn * X[D4_PERMS[d][k]];
                v %= mod;
                if (v < 0) v += mod;
                cur[k] = v;
            }
            if (first || cur < best) { best = cur; first = false; }
        }
    }
    return best;
}

struct Vec25Hash {
    size_t operator()(const Vec25& v) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 25; ++i) {
            h ^= (uint64_t)v[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return (size_t)h;
    }
};

static __int128 det4_128(const __int128 A[4][4]) {
    auto det3 = [&](int r0, int c0) -> __int128 {
        __int128 s[3][3];
        int rr = 0;
        for (int r = 0; r < 4; ++r) if (r != r0) {
            int cc = 0;
            for (int c = 0; c < 4; ++c) if (c != c0) s[rr][cc++] = A[r][c];
            ++rr;
        }
        return s[0][0] * (s[1][1]*s[2][2] - s[1][2]*s[2][1])
             - s[0][1] * (s[1][0]*s[2][2] - s[1][2]*s[2][0])
             + s[0][2] * (s[1][0]*s[2][1] - s[1][1]*s[2][0]);
    };
    __int128 tot = 0;
    for (int c = 0; c < 4; ++c) {
        __int128 term = A[0][c] * det3(0, c);
        tot += (c % 2 == 0) ? term : -term;
    }
    return tot;
}

static void eval_F_mod(const Vec25& X, int64_t mod_v5, int64_t mod_c, std::array<int64_t, 11>& out_F, int64_t& S2_out) {
    const int ch[11] = {0,1,2,3,4,5,6,7,8,10,11};
    __int128 L0 = 0;
    for (int t = 0; t < 5; ++t) L0 += (__int128)X[LINES[ch[0]][t]] * X[LINES[ch[0]][t]];
    S2_out = (int64_t)(L0 % mod_v5);
    if (S2_out < 0) S2_out += mod_v5;
    for (int qi = 0; qi < 10; ++qi) {
        __int128 Li = 0;
        for (int t = 0; t < 5; ++t) Li += (__int128)X[LINES[ch[qi + 1]][t]] * X[LINES[ch[qi + 1]][t]];
        __int128 diff = (Li - L0) % mod_v5;
        if (diff < 0) diff += mod_v5;
        out_F[qi] = (int64_t)diff;
    }
    __int128 A[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A[r][c] = X[(r + 1) * 5 + (c + 1)];
    __int128 dv = det4_128(A) % mod_c;
    if (dv < 0) dv += mod_c;
    out_F[10] = (int64_t)dv;
}

static void classify_X_mod(const Vec25& X, bool& in_lat, bool& in_4475, bool& in_any_u, int& dist) {
    in_lat = false;
    for (int li = 0; li < 8; ++li) {
        int64_t vals[5];
        for (int s = 0; s < 5; ++s) vals[s] = -1;
        bool ok = true;
        for (int k = 0; k < 25; ++k) {
            int s = LATINS[li][k];
            if (vals[s] < 0) vals[s] = X[k];
            else if (vals[s] != X[k]) { ok = false; break; }
        }
        if (ok) { in_lat = true; break; }
    }
    auto check_u = [&](int px) {
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (X[S5[px][i] * 5 + j] != X[S5[px][j] * 5 + i]) return false;
        return true;
    };
    in_4475 = check_u(44) || check_u(75);
    in_any_u = in_4475;
    if (!in_any_u) {
        for (int px = 0; px < 120; ++px) {
            if (check_u(px)) { in_any_u = true; break; }
        }
    }
    std::array<int64_t, 25> s = X;
    std::sort(s.begin(), s.end());
    dist = (int)(std::unique(s.begin(), s.end()) - s.begin());
}

static int mod_pow(int a, int e, int p) {
    int r = 1; a = (a % p + p) % p;
    while (e) { if (e & 1) r = (r * a) % p; a = (a * a) % p; e >>= 1; }
    return r;
}

static void build_J_mod_p(const Vec25& X, int p, int J[11][14]) {
    const int ch[11] = {0,1,2,3,4,5,6,7,8,10,11};
    int mul2 = (p == 2) ? 1 : 2;
    for (int qi = 0; qi < 10; ++qi) {
        int li = ch[qi + 1], l0 = ch[0];
        for (int a = 0; a < 14; ++a) {
            int64_t s = 0;
            for (int t = 0; t < 5; ++t) {
                s += mul2 * X[LINES[li][t]] * B14[a][LINES[li][t]];
                s -= mul2 * X[LINES[l0][t]] * B14[a][LINES[l0][t]];
            }
            s %= p; if (s < 0) s += p;
            J[qi][a] = (int)s;
        }
    }
    int A[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A[r][c] = (int)(X[(r + 1) * 5 + (c + 1)] % p);
    int cof[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            int sub[3][3], rr = 0;
            for (int r2 = 0; r2 < 4; ++r2) if (r2 != r) {
                int cc = 0;
                for (int c2 = 0; c2 < 4; ++c2) if (c2 != c) sub[rr][cc++] = A[r2][c2];
                ++rr;
            }
            int d = sub[0][0] * (sub[1][1]*sub[2][2] - sub[1][2]*sub[2][1])
                  - sub[0][1] * (sub[1][0]*sub[2][2] - sub[1][2]*sub[2][0])
                  + sub[0][2] * (sub[1][0]*sub[2][1] - sub[1][1]*sub[2][0]);
            d = (d % p + p) % p;
            cof[r][c] = ((r + c) % 2 == 0) ? d : ((p - d) % p);
        }
    }
    for (int a = 0; a < 14; ++a) {
        int g = 0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                g += B14[a][(r + 1) * 5 + (c + 1)] * cof[r][c];
        J[10][a] = (g % p + p) % p;
    }
}

static int jrank11_mod_big(const Vec25& X) {
    int J[11][14];
    const int P = 1000003;
    const int ch[11] = {0,1,2,3,4,5,6,7,8,10,11};
    for (int qi = 0; qi < 10; ++qi) {
        int li = ch[qi + 1], l0 = ch[0];
        for (int a = 0; a < 14; ++a) {
            __int128 s = 0;
            for (int t = 0; t < 5; ++t) {
                s += 2 * (__int128)X[LINES[li][t]] * B14[a][LINES[li][t]];
                s -= 2 * (__int128)X[LINES[l0][t]] * B14[a][LINES[l0][t]];
            }
            int v = (int)(s % P);
            if (v < 0) v += P;
            J[qi][a] = v;
        }
    }
    int64_t A[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A[r][c] = X[(r + 1) * 5 + (c + 1)] % P;
    int cof[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            int64_t sub[3][3]; int rr = 0;
            for (int r2 = 0; r2 < 4; ++r2) if (r2 != r) {
                int cc = 0;
                for (int c2 = 0; c2 < 4; ++c2) if (c2 != c) sub[rr][cc++] = A[r2][c2];
                ++rr;
            }
            __int128 d = (__int128)sub[0][0] * ((__int128)sub[1][1]*sub[2][2] - (__int128)sub[1][2]*sub[2][1])
                       - (__int128)sub[0][1] * ((__int128)sub[1][0]*sub[2][2] - (__int128)sub[1][2]*sub[2][0])
                       + (__int128)sub[0][2] * ((__int128)sub[1][0]*sub[2][1] - (__int128)sub[1][1]*sub[2][0]);
            int dm = (int)(d % P); if (dm < 0) dm += P;
            cof[r][c] = ((r + c) % 2 == 0) ? dm : ((P - dm) % P);
        }
    }
    for (int a = 0; a < 14; ++a) {
        int64_t g = 0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                g += (int64_t)B14[a][(r + 1) * 5 + (c + 1)] * cof[r][c];
        g %= P; if (g < 0) g += P;
        J[10][a] = (int)g;
    }
    int rk = 0;
    for (int c = 0; c < 14 && rk < 11; ++c) {
        int piv = -1;
        for (int r = rk; r < 11; ++r) if (J[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int k = c; k < 14; ++k) std::swap(J[rk][k], J[piv][k]);
        int64_t inv = 1, a = J[rk][c], e = P - 2;
        while (e) { if (e & 1) inv = (inv * a) % P; a = (a * a) % P; e >>= 1; }
        for (int k = c; k < 14; ++k) J[rk][k] = (int)((J[rk][k] * inv) % P);
        for (int r = 0; r < 11; ++r) {
            if (r == rk || J[r][c] == 0) continue;
            int64_t f = J[r][c];
            for (int k = c; k < 14; ++k) {
                J[r][k] = (int)((J[r][k] - f * J[rk][k]) % P);
                if (J[r][k] < 0) J[r][k] += P;
            }
        }
        ++rk;
    }
    return rk;
}

static int jrank_mod_p(const int J_in[11][14], int p) {
    int J[11][14];
    for (int r = 0; r < 11; ++r) for (int c = 0; c < 14; ++c) J[r][c] = J_in[r][c];
    int rk = 0;
    for (int c = 0; c < 14 && rk < 11; ++c) {
        int piv = -1;
        for (int r = rk; r < 11; ++r) if (J[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int k = c; k < 14; ++k) std::swap(J[rk][k], J[piv][k]);
        int inv = mod_pow(J[rk][c], p - 2, p);
        for (int k = c; k < 14; ++k) J[rk][k] = (J[rk][k] * inv) % p;
        for (int r = 0; r < 11; ++r) {
            if (r == rk || J[r][c] == 0) continue;
            int f = J[r][c];
            for (int k = c; k < 14; ++k) J[r][k] = (J[r][k] - f * J[rk][k] + p * p) % p;
        }
        ++rk;
    }
    return rk;
}

static std::vector<std::array<int, 14>> solve_linear_mod_p(const int J_in[11][14], const int rhs_in[11], int p, int cap = 1000000) {
    int M[11][15];
    for (int r = 0; r < 11; ++r) {
        for (int c = 0; c < 14; ++c) M[r][c] = J_in[r][c];
        M[r][14] = (rhs_in[r] % p + p) % p;
    }
    std::vector<int> piv_cols;
    int rk = 0;
    for (int c = 0; c < 14 && rk < 11; ++c) {
        int piv = -1;
        for (int r = rk; r < 11; ++r) if (M[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int k = c; k < 15; ++k) std::swap(M[rk][k], M[piv][k]);
        int inv = mod_pow(M[rk][c], p - 2, p);
        for (int k = c; k < 15; ++k) M[rk][k] = (M[rk][k] * inv) % p;
        for (int r = 0; r < 11; ++r) {
            if (r == rk || M[r][c] == 0) continue;
            int f = M[r][c];
            for (int k = c; k < 15; ++k) M[r][k] = (M[r][k] - f * M[rk][k] + p * p) % p;
        }
        piv_cols.push_back(c);
        ++rk;
    }
    for (int r = rk; r < 11; ++r) if (M[r][14] != 0) return {};
    std::vector<int> is_piv(14, 0), free_cols;
    for (int pc : piv_cols) is_piv[pc] = 1;
    for (int c = 0; c < 14; ++c) if (!is_piv[c]) free_cols.push_back(c);

    int nf = (int)free_cols.size();
    int total = 1;
    for (int i = 0; i < nf; ++i) {
        if (total > cap / p) { total = cap; break; }
        total *= p;
    }
    std::vector<std::array<int, 14>> sols;
    sols.reserve(std::min(total, cap));
    for (int idx = 0; idx < total; ++idx) {
        std::array<int, 14> v{};
        int tmp = idx;
        for (int i = 0; i < nf; ++i) { v[free_cols[i]] = tmp % p; tmp /= p; }
        for (int ri = 0; ri < rk; ++ri) {
            int val = M[ri][14];
            for (int fc : free_cols) val = (val - M[ri][fc] * v[fc] + p * p) % p;
            v[piv_cols[ri]] = val;
        }
        sols.push_back(v);
    }
    return sols;
}

static int p2_snf_emax(const Vec25& X, int E_cap = 16) {
    // 11 x 14 Jacobian over Z / 2^E_cap Z
    uint64_t Mmod = 1ULL << E_cap;
    uint64_t mask = Mmod - 1;
    uint64_t J[11][14];
    const int ch[11] = {0,1,2,3,4,5,6,7,8,10,11};
    for (int qi = 0; qi < 10; ++qi) {
        int li = ch[qi + 1], l0 = ch[0];
        for (int a = 0; a < 14; ++a) {
            __int128 s = 0;
            for (int t = 0; t < 5; ++t) {
                s += 2 * (__int128)X[LINES[li][t]] * B14[a][LINES[li][t]];
                s -= 2 * (__int128)X[LINES[l0][t]] * B14[a][LINES[l0][t]];
            }
            int64_t v = (int64_t)(s & (__int128)mask);
            J[qi][a] = (uint64_t)v;
        }
    }
    int64_t A[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A[r][c] = X[(r + 1) * 5 + (c + 1)] & (int64_t)mask;
    int64_t cof[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            __int128 sub[3][3]; int rr = 0;
            for (int r2 = 0; r2 < 4; ++r2) if (r2 != r) {
                int cc = 0;
                for (int c2 = 0; c2 < 4; ++c2) if (c2 != c) sub[rr][cc++] = A[r2][c2];
                ++rr;
            }
            __int128 d = sub[0][0] * (sub[1][1]*sub[2][2] - sub[1][2]*sub[2][1])
                       - sub[0][1] * (sub[1][0]*sub[2][2] - sub[1][2]*sub[2][0])
                       + sub[0][2] * (sub[1][0]*sub[2][1] - sub[1][1]*sub[2][0]);
            int64_t dm = (int64_t)(d & (__int128)mask);
            cof[r][c] = ((r + c) % 2 == 0) ? dm : ((-dm) & (int64_t)mask);
        }
    }
    for (int a = 0; a < 14; ++a) {
        __int128 g = 0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                g += (__int128)B14[a][(r + 1) * 5 + (c + 1)] * cof[r][c];
        J[10][a] = (uint64_t)((int64_t)g & (int64_t)mask);
    }
    auto v2 = [&](uint64_t x) { return x ? __builtin_ctzll(x & mask) : E_cap; };
    auto inv_mod_2k = [&](uint64_t u) {
        // u is odd, compute u^{-1} mod 2^E_cap via Newton
        uint64_t inv = 1;
        for (int i = 0; i < 6; ++i) inv = (inv * (2 - u * inv)) & mask;
        return inv;
    };
    int emax = 0;
    for (int k = 0; k < 11; ++k) {
        while (true) {
            int bv = E_cap, bi = -1, bj = -1;
            for (int i = k; i < 11; ++i)
                for (int j = k; j < 14; ++j) {
                    int tv = v2(J[i][j]);
                    if (tv < bv) { bv = tv; bi = i; bj = j; if (bv == 0) break; }
                }
            if (bi < 0) return E_cap;
            if (bi != k) for (int c = 0; c < 14; ++c) std::swap(J[k][c], J[bi][c]);
            if (bj != k) for (int r = 0; r < 11; ++r) std::swap(J[r][k], J[r][bj]);
            uint64_t unit = (J[k][k] >> bv) & mask;
            uint64_t invu = inv_mod_2k(unit);
            for (int j = k; j < 14; ++j) J[k][j] = (J[k][j] * invu) & mask;
            for (int i = k + 1; i < 11; ++i) {
                uint64_t q = (J[i][k] >> bv) & mask;
                if (q) for (int j = k; j < 14; ++j) J[i][j] = (J[i][j] - q * J[k][j]) & mask;
            }
            bool div_ok = true;
            for (int j = k + 1; j < 14; ++j) {
                if (v2(J[k][j]) < bv) { div_ok = false; break; }
            }
            if (div_ok) {
                for (int j = k + 1; j < 14; ++j) {
                    uint64_t q = (J[k][j] >> bv) & mask;
                    if (q) for (int i = k + 1; i < 11; ++i) J[i][j] = (J[i][j] - q * J[k][j]) & mask;
                }
                if (bv > emax) emax = bv;
                break;
            }
        }
    }
    return emax;
}

static void audit_p2_dfs() {
    std::cout << "=== P2 Exhaustive Mod 4 Seeds + DFS Smooth SNF Search ===\n";
    std::vector<Vec14> seeds;
    std::unordered_set<Vec25, Vec25Hash> seen;
    for (int mask = 1; mask < (1 << 14); ++mask) {
        Vec14 u{};
        for (int a = 0; a < 14; ++a) u[a] = (mask >> a) & 1;
        Vec25 X = u_to_X(u, 4);
        std::array<int64_t, 11> F; int64_t S2;
        eval_F_mod(X, 4, 2, F, S2);
        bool ok = true;
        for (int i = 0; i < 11; ++i) if (F[i] != 0) { ok = false; break; }
        if (!ok) continue;
        Vec25 X2 = u_to_X(u, 2);
        Vec25 cx = canon_X(X2, 2);
        if (seen.insert(cx).second) seeds.push_back(u);
    }
    std::cout << "  p=2 k=1 seeds=" << seeds.size() << "\n";
    std::mt19937_64 rng(777);
    std::set<int64_t> found_s2_mod16;
    long long nodes = 0;
    auto dfs = [&](auto& self, const Vec14& u, int k) -> void {
        if ((int)found_s2_mod16.size() >= 8 || nodes > 300000) return;
        ++nodes;
        int64_t pk = 1LL << k;
        int64_t pk1 = 1LL << (k + 1);
        int64_t pk2 = 1LL << (k + 2);
        Vec25 X = u_to_X(u, pk);
        if (k >= 9) {
            bool in_lat, in_4475, in_any_u; int dist;
            classify_X_mod(X, in_lat, in_4475, in_any_u, dist);
            if (!in_lat && !in_any_u && dist == 25) {
                int em = p2_snf_emax(X, 14);
                if (2 * em + 1 <= k) {
                    std::array<int64_t, 11> F; int64_t S2;
                    eval_F_mod(X, pk, pk, F, S2);
                    int64_t s16 = S2 % 16;
                    if (!found_s2_mod16.count(s16)) {
                        found_s2_mod16.insert(s16);
                        std::cout << "  [P2 CERTIFIED k=" << k << " emax=" << em << " S2_mod16=" << s16 << "] u:";
                        for (int a = 0; a < 14; ++a) std::cout << " " << u[a];
                        std::cout << "\n" << std::flush;
                    }
                    return;
                }
            }
        }
        if (k >= 14) return;
        Vec25 X2 = u_to_X(u, pk2);
        std::array<int64_t, 11> F; int64_t S2;
        eval_F_mod(X2, pk2, pk1, F, S2);
        int J[11][14];
        build_J_mod_p(X2, 2, J);
        int rhs[11];
        for (int i = 0; i < 10; ++i) rhs[i] = (int)((pk2 - F[i]) / pk1) % 2;
        rhs[10] = (int)((pk1 - F[10]) / pk) % 2;
        if (k == 1) {
            const int ch[11] = {0,1,2,3,4,5,6,7,8,10,11};
            for (int qi = 0; qi < 10; ++qi) {
                int li = ch[qi + 1], l0 = ch[0];
                for (int a = 0; a < 14; ++a) {
                    int s = 0;
                    for (int t = 0; t < 5; ++t) {
                        s += (int)((X2[LINES[li][t]] + 1) * B14[a][LINES[li][t]]);
                        s -= (int)((X2[LINES[l0][t]] + 1) * B14[a][LINES[l0][t]]);
                    }
                    J[qi][a] = (s % 2 + 2) % 2;
                }
            }
        }
        auto sols = solve_linear_mod_p(J, rhs, 2);
        std::shuffle(sols.begin(), sols.end(), rng);
        for (const auto& v : sols) {
            Vec14 u_nxt;
            for (int a = 0; a < 14; ++a) u_nxt[a] = u[a] + pk * v[a];
            self(self, u_nxt, k + 1);
            if ((int)found_s2_mod16.size() >= 8 || nodes > 300000) return;
        }
    };
    for (int trial = 0; trial < 4 && (int)found_s2_mod16.size() < 8; ++trial) {
        for (size_t si = 0; si < seeds.size() && (int)found_s2_mod16.size() < 8; ++si) {
            nodes = 0;
            dfs(dfs, seeds[si], 1);
        }
    }
    std::cout << "  P2 S2_mod16 classes found (" << found_s2_mod16.size() << "):";
    for (auto v : found_s2_mod16) std::cout << " " << v;
    std::cout << "\n";
}

static void audit_odd_p(int p, int max_k, bool bfs_first) {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << "=== Audit p = " << p << " (max_k=" << max_k << ") ===\n";
    struct Row { std::array<int, 5> v; };
    std::vector<std::vector<Row>> buckets(p);
    std::vector<std::vector<int>> sqrts(p);
    for (int x = 0; x < p; ++x) sqrts[(x * x) % p].push_back(x);
    int inv2 = (p + 1) / 2;
    std::array<int, 5> cur{};
    auto gen_rows = [&](auto& self, int idx, int s1, int s2) -> void {
        if (idx == 4) { cur[4] = (p - s1) % p; buckets[(s2 + cur[4]*cur[4])%p].push_back({cur}); return; }
        for (int x = 0; x < p; ++x) { cur[idx] = x; self(self, idx + 1, (s1 + x)%p, (s2 + x*x)%p); }
    };
    gen_rows(gen_rows, 0, 0, 0);

    std::vector<Vec14> cur_orbits;
    std::unordered_set<Vec25, Vec25Hash> seen;
    int smooth_out_seen = 0;
    std::set<int> smooth_s2_seen;
    for (int S2 = 0; S2 < p; ++S2) {
        const auto& B = buckets[S2];
        int nb = (int)B.size();
        for (int i0 = 0; i0 < nb && (bfs_first || !smooth_s2_seen.count(S2)); ++i0) { const auto& r0 = B[i0].v;
        for (int i1 = 0; i1 < nb && (bfs_first || !smooth_s2_seen.count(S2)); ++i1) { const auto& r1 = B[i1].v;
        for (int i2 = 0; i2 < nb && (bfs_first || !smooth_s2_seen.count(S2)); ++i2) { const auto& r2 = B[i2].v;
            int cands[5][2], ncand[5]; bool poss = true;
            for (int j = 0; j < 5; ++j) {
                int A = (r0[j]+r1[j]+r2[j])%p;
                int Q = (r0[j]*r0[j]+r1[j]*r1[j]+r2[j]*r2[j])%p;
                int disc = (2*S2 - 2*Q - A*A)%p; if (disc < 0) disc += p;
                const auto& sq = sqrts[disc]; if (sq.empty()) { poss = false; break; }
                ncand[j] = (int)sq.size();
                for (int k = 0; k < ncand[j]; ++k) cands[j][k] = (((sq[k]-A+p)%p)*inv2)%p;
            }
            if (!poss) continue;
            int r3[5], r4[5];
            for (int a0 = 0; a0 < ncand[0]; ++a0) { r3[0] = cands[0][a0]; r4[0] = (p-(r0[0]+r1[0]+r2[0]+r3[0])%p)%p;
            for (int a1 = 0; a1 < ncand[1]; ++a1) { r3[1] = cands[1][a1]; r4[1] = (p-(r0[1]+r1[1]+r2[1]+r3[1])%p)%p;
            for (int a2 = 0; a2 < ncand[2]; ++a2) { r3[2] = cands[2][a2]; r4[2] = (p-(r0[2]+r1[2]+r2[2]+r3[2])%p)%p;
            for (int a3 = 0; a3 < ncand[3]; ++a3) { r3[3] = cands[3][a3]; r4[3] = (p-(r0[3]+r1[3]+r2[3]+r3[3])%p)%p;
            for (int a4 = 0; a4 < ncand[4]; ++a4) { r3[4] = cands[4][a4]; r4[4] = (p-(r0[4]+r1[4]+r2[4]+r3[4])%p)%p;
                if ((r3[0]+r3[1]+r3[2]+r3[3]+r3[4])%p != 0) continue;
                if ((r0[0]+r1[1]+r2[2]+r3[3]+r4[4])%p != 0) continue;
                if ((r0[4]+r1[3]+r2[2]+r3[1]+r4[0])%p != 0) continue;
                if ((r3[0]*r3[0]+r3[1]*r3[1]+r3[2]*r3[2]+r3[3]*r3[3]+r3[4]*r3[4])%p != S2) continue;
                if ((r4[0]*r4[0]+r4[1]*r4[1]+r4[2]*r4[2]+r4[3]*r4[3]+r4[4]*r4[4])%p != S2) continue;
                if ((r0[0]*r0[0]+r1[1]*r1[1]+r2[2]*r2[2]+r3[3]*r3[3]+r4[4]*r4[4])%p != S2) continue;
                if ((r0[4]*r0[4]+r1[3]*r1[3]+r2[2]*r2[2]+r3[1]*r3[1]+r4[0]*r4[0])%p != S2) continue;
                Vec25 X;
                for (int j = 0; j < 5; ++j) {
                    X[j] = r0[j]; X[5+j] = r1[j]; X[10+j] = r2[j]; X[15+j] = r3[j]; X[20+j] = r4[j];
                }
                __int128 A4[4][4];
                for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) A4[r][c] = X[(r+1)*5+(c+1)];
                if (det4_128(A4) % p != 0) continue;
                bool nz = false; for (int k = 0; k < 25; ++k) if (X[k]) { nz = true; break; }
                if (!nz) continue;

                Vec25 cx = canon_X(X, p);
                if (!seen.insert(cx).second) continue;

                bool in_lat, in_4475, in_any_u; int dist;
                classify_X_mod(X, in_lat, in_4475, in_any_u, dist);
                int J[11][14]; build_J_mod_p(X, p, J);
                int rk = jrank_mod_p(J, p);
                if ((in_lat || in_4475) && rk == 11) continue; // Hensel-trapped inside closed 2D component!
                if (!in_lat && !in_any_u && rk == 11) {
                    ++smooth_out_seen;
                    if (!smooth_s2_seen.count(S2)) {
                        smooth_s2_seen.insert(S2);
                        Vec14 u = X_to_u(X, p);
                        std::cout << "  [k=1 SMOOTH e=0 OUT S2=" << S2 << "] u:";
                        for (int a = 0; a < 14; ++a) std::cout << " " << u[a];
                        std::cout << "\n";
                    }
                    if (!bfs_first) continue; // for p=7 skip smooth QR, only keep NQR/singular for k=2!
                }
                if (!bfs_first && (S2 == 0 || S2 == 1 || S2 == 2 || S2 == 4)) continue;
                cur_orbits.push_back(X_to_u(X, p));
            }}}}}
        }}}
    }
    if (!bfs_first) {
        std::cout << "  p=" << p << " smooth_out_orbits=" << smooth_out_seen << " S2_classes=" << smooth_s2_seen.size()
                  << " NQR_k1_orbits=" << cur_orbits.size() << "\n" << std::flush;
    } else {
        std::cout << "  k=1 active orbits (excl smooth in_deg)=" << cur_orbits.size() << "\n" << std::flush;
    }

    int64_t pk = p;
    for (int k = 1; k < max_k; ++k) {
        int64_t pk1 = pk * p;
        std::vector<Vec14> next_orbits;
        std::unordered_set<Vec25, Vec25Hash> seen_nxt;
        int out_all = 0, out_j11_p = 0, out_j11_Q = 0, d25_out_Q11 = 0;
        std::set<int64_t> s2_out_set, rkp11_s2_seen;
        for (const auto& u : cur_orbits) {
            Vec25 X = u_to_X(u, pk1);
            std::array<int64_t, 11> F; int64_t S2;
            eval_F_mod(X, pk1, pk1, F, S2);
            int J[11][14];
            build_J_mod_p(X, p, J);
            int rhs[11];
            for (int i = 0; i < 11; ++i) rhs[i] = (int)((pk1 - F[i]) / pk) % p;
            auto sols = solve_linear_mod_p(J, rhs, p, 50000);
            for (const auto& v : sols) {
                Vec14 u2;
                for (int a = 0; a < 14; ++a) u2[a] = u[a] + pk * v[a];
                Vec25 X2 = u_to_X(u2, pk1);
                std::array<int64_t, 11> F2; int64_t S2_2;
                eval_F_mod(X2, pk1, pk1, F2, S2_2);
                Vec25 cx = canon_X(X2, pk1);
                if (!seen_nxt.insert(cx).second) continue;

                bool in_lat, in_4475, in_any_u; int dist;
                classify_X_mod(X2, in_lat, in_4475, in_any_u, dist);
                int J2[11][14]; build_J_mod_p(X2, p, J2);
                int rkp = jrank_mod_p(J2, p);
                if ((in_lat || in_4475) && rkp == 11) continue; // trapped!

                int rkq = jrank11_mod_big(X2);
                if (!in_lat && !in_any_u) {
                    ++out_all;
                    s2_out_set.insert(S2_2);
                    if (rkp == 11) {
                        ++out_j11_p;
                        if (!rkp11_s2_seen.count(S2_2)) {
                            rkp11_s2_seen.insert(S2_2);
                            std::cout << "  [SMOOTH k=" << (k + 1) << " S2=" << S2_2 << " rkp=11] u:";
                            for (int a = 0; a < 14; ++a) std::cout << " " << u2[a];
                            std::cout << "\n" << std::flush;
                        }
                    }
                    if (rkq == 11) {
                        ++out_j11_Q;
                        if (dist == 25) ++d25_out_Q11;
                    }
                }
                if (next_orbits.size() < 50000) next_orbits.push_back(u2);
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  k=" << (k + 1) << " (" << dt << "s): orbits=" << next_orbits.size()
                  << " out_allU=" << out_all << " out_rkp11=" << out_j11_p << " out_rkQ11=" << out_j11_Q
                  << " d25_rkQ11=" << d25_out_Q11 << " S2_out_cnt=" << s2_out_set.size()
                  << " rkp11_S2_cnt=" << rkp11_s2_seen.size() << "\n" << std::flush;
        cur_orbits.swap(next_orbits);
        pk = pk1;
        if (cur_orbits.empty() || cur_orbits.size() >= 50000 || k + 1 >= 2) break;
    }
}

int main(int argc, char** argv) {
    init_d4();
    for (int a = 0; a < 14; ++a) for (int k = 0; k < 25; ++k) std::cin >> B14[a][k];
    for (int a = 0; a < 14; ++a) for (int k = 0; k < 25; ++k) std::cin >> L_INV[a][k];
    for (int m = 0; m < 12; ++m) for (int t = 0; t < 5; ++t) std::cin >> LINES[m][t];
    for (int li = 0; li < 8; ++li) for (int k = 0; k < 25; ++k) std::cin >> LATINS[li][k];
    for (int px = 0; px < 120; ++px) for (int i = 0; i < 5; ++i) std::cin >> S5[px][i];
    int which = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (which == 0 || which == 2) audit_p2_dfs();
    if (which == 0 || which == 3) audit_odd_p(3, 2, true);
    if (which == 0 || which == 5) audit_odd_p(5, 2, true);
    if (which == 0 || which == 7) audit_odd_p(7, 2, false);
    return 0;
}
