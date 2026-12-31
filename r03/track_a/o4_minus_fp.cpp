#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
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

struct FpTables {
    int p;
    vector<int> inv;
    vector<int> sqrt1; // -1 if non-residue, else one square root in [0, p-1]
    FpTables(int p_) : p(p_), inv(p_, 0), sqrt1(p_, -1) {
        for (int i = 1; i < p; ++i) inv[i] = powmod(i, p - 2, p);
        sqrt1[0] = 0;
        for (int i = 1; i < p; ++i) {
            int sq = (i * i) % p;
            if (sqrt1[sq] == -1) sqrt1[sq] = i;
        }
    }
};

// Build 5x5 M_W(a, b) mod p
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

struct FpResult {
    int p;
    i64 total_o4m_tr1; // Total points in O^-(1_5^perp, F_p) with Tr(Q)=1
    i64 cond12_points; // Points satisfying Tr=1, Cond1, Cond2
    i64 w_total;       // Total points on 2D surface W(F_p)
    i64 w_d25;         // 25-distinct points on W(F_p)
    double sec;
};

static FpResult run_fp_census(int p, bool verify_bruteforce = false) {
    auto t0 = chrono::steady_clock::now();
    FpTables T(p);
    int inv5 = T.inv[5];

    // Enumerate all projective points [a] in P(1_5^perp(F_p)) with ||a||^2 != 0 mod p
    // Normalize first nonzero coordinate of a to 1.
    vector<array<int, 5>> a_list;
    a_list.reserve(p * p * p + p * p + p + 1);
    for (int fnz = 0; fnz < 4; ++fnz) {
        // Coordinates before fnz are 0, a[fnz] = 1
        // Remaining 3 free coordinates before last coordinate a[4] = -(sum)
        auto push_a = [&](int a0, int a1, int a2, int a3) {
            int a4 = modp(-(a0 + a1 + a2 + a3), p);
            int na = (a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4) % p;
            if (na != 0) a_list.push_back({a0, a1, a2, a3, a4});
        };
        if (fnz == 0) {
            for (int a1 = 0; a1 < p; ++a1)
                for (int a2 = 0; a2 < p; ++a2)
                    for (int a3 = 0; a3 < p; ++a3)
                        push_a(1, a1, a2, a3);
        } else if (fnz == 1) {
            for (int a2 = 0; a2 < p; ++a2)
                for (int a3 = 0; a3 < p; ++a3)
                    push_a(0, 1, a2, a3);
        } else if (fnz == 2) {
            for (int a3 = 0; a3 < p; ++a3)
                push_a(0, 0, 1, a3);
        } else {
            push_a(0, 0, 0, 1);
        }
    }

    i64 total_o4m_tr1 = 0;
    i64 cond12_points = 0;
    i64 w_total = 0;
    i64 w_d25 = 0;

    auto process_ab = [&](const int a[5], int na, int inv_na, int sa4, int aa_d1, const int b[5]) {
        int nb = (b[0]*b[0] + b[1]*b[1] + b[2]*b[2] + b[3]*b[3] + b[4]*b[4]) % p;
        if (nb == 0) return;
        int prod5 = (int)((i64)5 * na % p * nb % p);
        int s = T.sqrt1[prod5];
        if (s <= 0) return; // prod5 == 0 impossible since na,nb != 0 and p >= 11

        total_o4m_tr1 += 2; // +- R_W

        // Condition 2: nb * aa_d1 == na * bb_d1 mod p
        int bb_d1 = (b[0]*b[4] + b[1]*b[3] + b[2]*b[2] + b[3]*b[1] + b[4]*b[0]) % p;
        if ((na * bb_d1 - nb * aa_d1) % p != 0) return;

        // Condition 1: 5*(nb^2*sa4 + na^2*sb4 - 2*na*nb*sa2b2) == 4*na^2*nb^2 mod p
        int sb4 = 0, sa2b2 = 0;
        for (int i = 0; i < 5; ++i) {
            int b2 = (b[i] * b[i]) % p;
            int a2 = (a[i] * a[i]) % p;
            sb4 = (sb4 + b2 * b2) % p;
            sa2b2 = (sa2b2 + a2 * b2) % p;
        }
        int na2 = (na * na) % p, nb2 = (nb * nb) % p;
        int lhs = modp((i64)5 * ((i64)nb2 * sa4 + (i64)na2 * sb4 - (i64)2 * na * nb % p * sa2b2), p);
        int rhs = (int)((i64)4 * na2 % p * nb2 % p);
        if (lhs != rhs) return;

        cond12_points += 2;

        // Build M_W and check Condition 3 (S2(D1) == 20 mod p) for both +- s
        // Note: R_W = M_W / (5*s), where 5*s = s_denom where s^2 = 5*na*nb => (5s)^2?
        // Wait! Earlier: prod = na*nb = 5*s_orig^2, so (5*s_orig)^2 = 5*na*nb!
        // Here s = sqrt(5*na*nb) mod p, so s IS 5*s_orig mod p!
        // Let's verify: R_W = M_W / s mod p, and X = 5*Q - J_5 = 5*(a*a^T/na - b*b^T/nb +- M_W/s)!
        int M[5][5];
        build_MW_mod(a, b, p, M);
        int inv_nb = T.inv[nb];
        int inv_s = T.inv[s]; // wait: 5 * R_W = 5 * M_W / s!
        int fa = (5 * inv_na) % p;
        int fb = (5 * inv_nb) % p;
        int fw = (5 * inv_s) % p;

        for (int sign : {1, -1}) {
            int s2_d1 = 0;
            for (int i = 0; i < 5; ++i) {
                int j = 4 - i;
                int val = modp((i64)fa * a[i] * a[j] - (i64)fb * b[i] * b[j] + (i64)sign * fw * M[i][j], p);
                s2_d1 = (s2_d1 + val * val) % p;
            }
            if (s2_d1 != (20 % p)) continue;

            w_total++;
            // Check 25 distinctness in X (actually checking Q = (X+1)/5 is equivalent)
            uint64_t seen_lo = 0, seen_hi = 0; // supports p <= 127
            bool distinct = true;
            for (int i = 0; i < 5 && distinct; ++i) {
                for (int j = 0; j < 5; ++j) {
                    int val = modp((i64)fa * a[i] * a[j] - (i64)fb * b[i] * b[j] + (i64)sign * fw * M[i][j], p);
                    if (val < 64) {
                        uint64_t bit = 1ULL << val;
                        if (seen_lo & bit) { distinct = false; break; }
                        seen_lo |= bit;
                    } else {
                        uint64_t bit = 1ULL << (val - 64);
                        if (seen_hi & bit) { distinct = false; break; }
                        seen_hi |= bit;
                    }
                }
            }
            if (distinct) w_d25++;
        }
    };

    for (const auto& av : a_list) {
        int a[5] = {av[0], av[1], av[2], av[3], av[4]};
        int na = (a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3] + a[4]*a[4]) % p;
        int inv_na = T.inv[na];
        int sa4 = 0;
        for (int i = 0; i < 5; ++i) { int a2 = (a[i]*a[i]) % p; sa4 = (sa4 + a2*a2) % p; }
        int aa_d1 = (a[0]*a[4] + a[1]*a[3] + a[2]*a[2] + a[3]*a[1] + a[4]*a[0]) % p;

        // Build 3 basis vectors e0, e1, e2 of <1, a>^perp over F_p
        // Since sum(a) = 0 and a[fnz] = 1, pick one pivot for 1_5 (different from fnz) and pivot fnz for a!
        // Actually simple 2x5 RREF:
        int mat[2][5];
        for (int c = 0; c < 5; ++c) { mat[0][c] = 1; mat[1][c] = a[c]; }
        // Row 0 pivot at col 0 (mat[0][0] = 1)
        int f0 = mat[1][0];
        for (int c = 0; c < 5; ++c) mat[1][c] = modp(mat[1][c] - f0 * mat[0][c], p);
        int p1 = -1;
        for (int c = 1; c < 5; ++c) if (mat[1][c] != 0) { p1 = c; break; }
        int inv_p1 = T.inv[mat[1][p1]];
        for (int c = 0; c < 5; ++c) mat[1][c] = (mat[1][c] * inv_p1) % p;
        int f1 = mat[0][p1];
        for (int c = 0; c < 5; ++c) mat[0][c] = modp(mat[0][c] - f1 * mat[1][c], p);
        // Free columns are {1,2,3,4} \ {p1}
        int free_cols[3], fc_idx = 0;
        for (int c = 1; c < 5; ++c) if (c != p1) free_cols[fc_idx++] = c;
        int basis[3][5] = {};
        for (int k = 0; k < 3; ++k) {
            int fc = free_cols[k];
            basis[k][fc] = 1;
            basis[k][0] = modp(-mat[0][fc], p);
            basis[k][p1] = modp(-mat[1][fc], p);
        }

        if (verify_bruteforce) {
            // Enumerate all [b] in P^2(F_p)
            for (int x = 0; x < p; ++x) {
                for (int y = 0; y < p; ++y) {
                    int b[5];
                    for (int i = 0; i < 5; ++i)
                        b[i] = (x * basis[0][i] + y * basis[1][i] + basis[2][i]) % p;
                    process_ab(a, na, inv_na, sa4, aa_d1, b);
                }
            }
            for (int x = 0; x < p; ++x) {
                int b[5];
                for (int i = 0; i < 5; ++i)
                    b[i] = (x * basis[0][i] + basis[1][i]) % p;
                process_ab(a, na, inv_na, sa4, aa_d1, b);
            }
            process_ab(a, na, inv_na, sa4, aa_d1, basis[0]);
        } else {
            // Fast O(p^2) only for total_o4m_tr1? Wait: if we want EXACT total_o4m_tr1 AND fast W(F_p),
            // let's compute total_o4m_tr1 analytically or directly?
            // Wait: at p <= 53, let's check how fast the brute-force P^2 loop is first!
            // Actually, we can solve Condition 2 directly for W(F_p) AND count total_o4m_tr1 with P^2!
            // Wait: if P^2 loop is already < 1s for p=53, we get BOTH total_o4m_tr1 AND W(F_p) in one clean pass!
            // Let's test P^2 loop timing!
            for (int x = 0; x < p; ++x) {
                for (int y = 0; y < p; ++y) {
                    int b[5];
                    for (int i = 0; i < 5; ++i)
                        b[i] = (x * basis[0][i] + y * basis[1][i] + basis[2][i]) % p;
                    process_ab(a, na, inv_na, sa4, aa_d1, b);
                }
            }
            for (int x = 0; x < p; ++x) {
                int b[5];
                for (int i = 0; i < 5; ++i)
                    b[i] = (x * basis[0][i] + basis[1][i]) % p;
                process_ab(a, na, inv_na, sa4, aa_d1, b);
            }
            process_ab(a, na, inv_na, sa4, aa_d1, basis[0]);
        }
        (void)inv5;
    }

    auto t1 = chrono::steady_clock::now();
    double sec = chrono::duration<double>(t1 - t0).count();
    return {p, total_o4m_tr1, cond12_points, w_total, w_d25, sec};
}

int main() {
    vector<int> primes = {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    cout << "p\ttotal_o4m_tr1\tcond12\tw_total\tw_d25\tw_total/p^2\tw_d25/p^2\tsec\n";
    for (int p : primes) {
        auto r = run_fp_census(p, false);
        double p2 = (double)p * p;
        cout << r.p << "\t" << r.total_o4m_tr1 << "\t" << r.cond12_points
             << "\t" << r.w_total << "\t" << r.w_d25
             << "\t" << (r.w_total / p2) << "\t" << (r.w_d25 / p2)
             << "\t" << r.sec << "\n";
        cout.flush();
    }
    return 0;
}
