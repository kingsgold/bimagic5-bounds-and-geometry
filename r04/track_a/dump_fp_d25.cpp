#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <set>
#include <vector>

using namespace std;
using i64 = long long;

static int modp(i64 x, int p) {
    int r = (int)(x % p);
    return r < 0 ? r + p : r;
}

static int powmod(int a, int e, int p) {
    int r = 1;
    a %= p;
    while (e > 0) {
        if (e & 1) r = (int)((i64)r * a % p);
        a = (int)((i64)a * a % p);
        e >>= 1;
    }
    return r;
}

// 8 simultaneous permutations preserving {D0, D1}: centralizer of (0,4)(1,3)(2) in S5
static const int SYM8[8][5] = {
    {0, 1, 2, 3, 4},
    {4, 1, 2, 3, 0},
    {0, 3, 2, 1, 4},
    {4, 3, 2, 1, 0},
    {1, 0, 2, 4, 3},
    {3, 0, 2, 4, 1},
    {1, 4, 2, 0, 3},
    {3, 4, 2, 0, 1},
};

static array<int, 25> canonicalize_X(const int X[5][5], int p) {
    array<int, 25> best;
    best.fill(p);
    for (int neg = 0; neg < 2; ++neg) {
        for (int tr = 0; tr < 2; ++tr) {
            for (int lp = 0; lp < 2; ++lp) { // left multiply by P_anti (row i -> 4-i)
                for (int s = 0; s < 8; ++s) {
                    array<int, 25> cur;
                    for (int i = 0; i < 5; ++i) {
                        for (int j = 0; j < 5; ++j) {
                            int r = lp ? (4 - SYM8[s][i]) : SYM8[s][i];
                            int c = SYM8[s][j];
                            int val = tr ? X[c][r] : X[r][c];
                            if (neg) val = modp(-val, p);
                            cur[i * 5 + j] = val;
                        }
                    }
                    if (cur < best) best = cur;
                }
            }
        }
    }
    return best;
}

static void build_MW_mod(const int a[5], const int b[5], int p, int M[5][5]) {
    for (int i = 0; i < 5; ++i) M[i][i] = 0;
    for (int l = 0; l < 5; ++l) {
        for (int m = l + 1; m < 5; ++m) {
            int rem[3], idx = 0;
            for (int x = 0; x < 5; ++x) if (x != l && x != m) rem[idx++] = x;
            int u0 = rem[0], u1 = rem[1], u2 = rem[2];
            int perm[5] = {u0, u1, u2, l, m};
            int inv_cnt = 0;
            for (int u = 0; u < 5; ++u)
                for (int v = u + 1; v < 5; ++v)
                    if (perm[u] > perm[v]) ++inv_cnt;
            int sgn = (inv_cnt % 2 == 0) ? 1 : -1;
            int det3 = modp(
                (i64)(a[u1] * b[u2] - a[u2] * b[u1])
                - (i64)(a[u0] * b[u2] - a[u2] * b[u0])
                + (i64)(a[u0] * b[u1] - a[u1] * b[u0]),
                p
            );
            int val = (sgn == 1) ? det3 : modp(-det3, p);
            M[l][m] = val;
            M[m][l] = modp(-val, p);
        }
    }
}

int main() {
    vector<int> primes = {73, 79, 83, 89, 97};
    for (int p : primes) {
        vector<int> inv(p, 0), sqrt1(p, -1);
        for (int i = 1; i < p; ++i) inv[i] = powmod(i, p - 2, p);
        sqrt1[0] = 0;
        for (int i = 1; i < p; ++i) {
            int sq = (i * i) % p;
            if (sqrt1[sq] == -1) sqrt1[sq] = i;
        }

        vector<array<int, 5>> a_list;
        auto push_a_canon = [&](int a0, int a1, int a2, int a3) {
            int a4 = modp(-(a0 + a1 + a2 + a3), p);
            int na = (a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4) % p;
            if (na == 0) return;
            array<int, 5> orig = {a0, a1, a2, a3, a4};
            array<int, 5> best = orig;
            for (int neg = 0; neg < 2; ++neg) {
                for (int s = 0; s < 8; ++s) {
                    array<int, 5> cur;
                    for (int i = 0; i < 5; ++i) {
                        int v = orig[SYM8[s][i]];
                        cur[i] = neg ? modp(-v, p) : v;
                    }
                    // normalize first nonzero to 1 projectively
                    int fn = 0;
                    while (fn < 5 && cur[fn] == 0) ++fn;
                    int iv = inv[cur[fn]];
                    for (int i = 0; i < 5; ++i) cur[i] = (cur[i] * iv) % p;
                    if (cur < best) best = cur;
                }
            }
            if (best == orig) a_list.push_back(orig);
        };
        for (int fnz = 0; fnz < 4; ++fnz) {
            if (fnz == 0) {
                for (int a1 = 0; a1 < p; ++a1)
                    for (int a2 = 0; a2 < p; ++a2)
                        for (int a3 = 0; a3 < p; ++a3)
                            push_a_canon(1, a1, a2, a3);
            } else if (fnz == 1) {
                for (int a2 = 0; a2 < p; ++a2)
                    for (int a3 = 0; a3 < p; ++a3)
                        push_a_canon(0, 1, a2, a3);
            } else if (fnz == 2) {
                for (int a3 = 0; a3 < p; ++a3)
                    push_a_canon(0, 0, 1, a3);
            } else {
                push_a_canon(0, 0, 0, 1);
            }
        }

        set<array<int, 25>> seen_orbits;
        int total_d25 = 0;

        auto check_b = [&](const int a[5], int na, int inv_na, int sa4, int aa_d1, const int b[5]) {
            int nb = (b[0]*b[0] + b[1]*b[1] + b[2]*b[2] + b[3]*b[3] + b[4]*b[4]) % p;
            if (nb == 0) return;
            int prod5 = (int)((i64)5 * na % p * nb % p);
            int s = sqrt1[prod5];
            if (s <= 0) return;
            int bb_d1 = (b[0]*b[4] + b[1]*b[3] + b[2]*b[2] + b[3]*b[1] + b[4]*b[0]) % p;
            if ((na * bb_d1 - nb * aa_d1) % p != 0) return;

            int sb4 = 0, sa2b2 = 0;
            for (int i = 0; i < 5; ++i) {
                int b2 = (b[i]*b[i]) % p;
                int a2 = (a[i]*a[i]) % p;
                sb4 = (sb4 + b2*b2) % p;
                sa2b2 = (sa2b2 + a2*b2) % p;
            }
            int na2 = (na*na)%p, nb2 = (nb*nb)%p;
            int lhs = modp((i64)5 * ((i64)nb2*sa4 + (i64)na2*sb4 - (i64)2*na*nb%p*sa2b2), p);
            int rhs = (int)((i64)4 * na2 % p * nb2 % p);
            if (lhs != rhs) return;

            int M[5][5];
            build_MW_mod(a, b, p, M);
            int fa = (5 * inv_na) % p;
            int fb = (5 * inv[nb]) % p;
            int fw = (5 * inv[s]) % p;

            for (int sign : {1, -1}) {
                int s2_d1 = 0;
                int X[5][5];
                bool seen[128] = {};
                int dist = 0;
                for (int i = 0; i < 5; ++i) {
                    for (int j = 0; j < 5; ++j) {
                        int v = modp((i64)fa * a[i] * a[j] - (i64)fb * b[i] * b[j] + (i64)sign * fw * M[i][j], p);
                        X[i][j] = v;
                        if (!seen[v]) { seen[v] = true; ++dist; }
                    }
                    int v = X[i][4-i];
                    s2_d1 = (s2_d1 + v*v) % p;
                }
                if (s2_d1 != (20 % p) || dist != 25) continue;
                total_d25++;
                auto canon = canonicalize_X(X, p);
                if (seen_orbits.insert(canon).second) {
                    cout << "ORBIT p=" << p << " a=" << a[0]<<","<<a[1]<<","<<a[2]<<","<<a[3]<<","<<a[4]
                         << " b=" << b[0]<<","<<b[1]<<","<<b[2]<<","<<b[3]<<","<<b[4]
                         << " sign=" << sign << "\n";
                }
            }
        };

        for (const auto& av : a_list) {
            int a[5] = {av[0], av[1], av[2], av[3], av[4]};
            int na = (a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3] + a[4]*a[4]) % p;
            int inv_na = inv[na];
            int sa4 = 0;
            for (int i = 0; i < 5; ++i) { int a2 = (a[i]*a[i]) % p; sa4 = (sa4 + a2*a2) % p; }
            int aa_d1 = (a[0]*a[4] + a[1]*a[3] + a[2]*a[2] + a[3]*a[1] + a[4]*a[0]) % p;

            int mat[2][5];
            for (int c = 0; c < 5; ++c) { mat[0][c] = 1; mat[1][c] = a[c]; }
            int f0 = mat[1][0];
            for (int c = 0; c < 5; ++c) mat[1][c] = modp(mat[1][c] - f0 * mat[0][c], p);
            int p1 = -1;
            for (int c = 1; c < 5; ++c) if (mat[1][c] != 0) { p1 = c; break; }
            int inv_p1 = inv[mat[1][p1]];
            for (int c = 0; c < 5; ++c) mat[1][c] = (mat[1][c] * inv_p1) % p;
            int f1 = mat[0][p1];
            for (int c = 0; c < 5; ++c) mat[0][c] = modp(mat[0][c] - f1 * mat[1][c], p);
            int free_cols[3], fc_idx = 0;
            for (int c = 1; c < 5; ++c) if (c != p1) free_cols[fc_idx++] = c;
            int basis[3][5] = {};
            for (int k = 0; k < 3; ++k) {
                int fc = free_cols[k];
                basis[k][fc] = 1;
                basis[k][0] = modp(-mat[0][fc], p);
                basis[k][p1] = modp(-mat[1][fc], p);
            }

            auto dot_norm = [&](const int u[5], const int v[5]) {
                return (u[0]*v[0] + u[1]*v[1] + u[2]*v[2] + u[3]*v[3] + u[4]*v[4]) % p;
            };
            auto dot_d1 = [&](const int u[5], const int v[5]) {
                return (u[0]*v[4] + u[1]*v[3] + u[2]*v[2] + u[3]*v[1] + u[4]*v[0]) % p;
            };
            const int* e = basis[0];
            int ee_n = dot_norm(e, e), ee_d = dot_d1(e, e);
            int A = modp((i64)aa_d1 * ee_n - (i64)na * ee_d, p);

            auto solve_line = [&](const int v[5]) {
                int ev_n = dot_norm(e, v), ev_d = dot_d1(e, v);
                int vv_n = dot_norm(v, v), vv_d = dot_d1(v, v);
                int B = modp(2 * ((i64)aa_d1 * ev_n - (i64)na * ev_d), p);
                int C = modp((i64)aa_d1 * vv_n - (i64)na * vv_d, p);
                if (A == 0) {
                    if (B == 0) {
                        if (C == 0) {
                            for (int x = 0; x < p; ++x) {
                                int b[5];
                                for (int i = 0; i < 5; ++i) b[i] = (x * e[i] + v[i]) % p;
                                check_b(a, na, inv_na, sa4, aa_d1, b);
                            }
                        }
                    } else {
                        int x = modp(-(i64)C * inv[B], p);
                        int b[5];
                        for (int i = 0; i < 5; ++i) b[i] = (x * e[i] + v[i]) % p;
                        check_b(a, na, inv_na, sa4, aa_d1, b);
                    }
                } else {
                    int disc = modp((i64)B * B - (i64)4 * A * C, p);
                    int r = sqrt1[disc];
                    if (r < 0) return;
                    int inv2A = inv[(2 * A) % p];
                    int x1 = modp((i64)(-B + r) * inv2A, p);
                    int b1[5];
                    for (int i = 0; i < 5; ++i) b1[i] = (x1 * e[i] + v[i]) % p;
                    check_b(a, na, inv_na, sa4, aa_d1, b1);
                    if (r != 0) {
                        int x2 = modp((i64)(-B - r) * inv2A, p);
                        int b2[5];
                        for (int i = 0; i < 5; ++i) b2[i] = (x2 * e[i] + v[i]) % p;
                        check_b(a, na, inv_na, sa4, aa_d1, b2);
                    }
                }
            };

            for (int y = 0; y < p; ++y) {
                int v[5];
                for (int i = 0; i < 5; ++i) v[i] = (y * basis[1][i] + basis[2][i]) % p;
                solve_line(v);
            }
            solve_line(basis[1]);
            check_b(a, na, inv_na, sa4, aa_d1, basis[0]);
        }
        cerr << "p=" << p << " total_d25=" << total_d25 << " orbits=" << seen_orbits.size() << "\n";
    }
    return 0;
}
