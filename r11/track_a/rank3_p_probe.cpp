// Round 11 Track A: Exhaustive F_p census of V_{rk3}(F_p) = {X in V_5(F_p) : c(X) = 0} for p in {2,3,5,7}.
// Checks membership in Latin_8, all 120 U_pi, distinct entry count, and 11x14 Jacobian rank mod p.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

static int B14[14][25];
static int LINES[12][5];
static int LATINS[8][25];
static int S5[120][5];

static int mod_pow(int a, int e, int p) {
    int r = 1; a = (a % p + p) % p;
    while (e) { if (e & 1) r = (r * a) % p; a = (a * a) % p; e >>= 1; }
    return r;
}

static int det4_mod(const int A[4][4], int p) {
    // cofactor expansion
    auto det3 = [&](int r0, int c0) {
        int sub[3][3], rr = 0;
        for (int r = 0; r < 4; ++r) if (r != r0) {
            int cc = 0;
            for (int c = 0; c < 4; ++c) if (c != c0) sub[rr][cc++] = A[r][c];
            ++rr;
        }
        int d = sub[0][0] * (sub[1][1]*sub[2][2] - sub[1][2]*sub[2][1])
              - sub[0][1] * (sub[1][0]*sub[2][2] - sub[1][2]*sub[2][0])
              + sub[0][2] * (sub[1][0]*sub[2][1] - sub[1][1]*sub[2][0]);
        return (d % p + p) % p;
    };
    int tot = 0;
    for (int c = 0; c < 4; ++c) {
        int term = (A[0][c] * det3(0, c)) % p;
        if (c % 2 == 0) tot = (tot + term) % p;
        else tot = (tot - term + p) % p;
    }
    return tot;
}

static int jrank11_mod(const int X[25], int p) {
    // 10 V_5 equations (L_i - L_0 for chosen=[0..8,10,11]) + 1 c(X)=det(X[1..4,1..4])
    //Wait: at p=2, 2*X = 0 mod 2!! Let's note that for p=2, d(L_i - L_0)/dx = 2*X = 0 mod 2 ALWAYS!
    const int ch[11] = {0,1,2,3,4,5,6,7,8,10,11};
    int J[11][14];
    for (int qi = 0; qi < 10; ++qi) {
        int li = ch[qi + 1], l0 = ch[0];
        for (int a = 0; a < 14; ++a) {
            int s = 0;
            for (int t = 0; t < 5; ++t) {
                s += 2 * X[LINES[li][t]] * B14[a][LINES[li][t]];
                s -= 2 * X[LINES[l0][t]] * B14[a][LINES[l0][t]];
            }
            J[qi][a] = (s % p + p) % p;
        }
    }
    int A[4][4];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A[r][c] = X[(r + 1) * 5 + (c + 1)];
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

static void classify_X(const int X[25], int p, bool& in_lat, bool& in_u44_75, bool& in_any_u, int& dist) {
    in_lat = false;
    for (int li = 0; li < 8; ++li) {
        int vals[5];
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
    in_u44_75 = check_u(44) || check_u(75);
    in_any_u = in_u44_75;
    if (!in_any_u) {
        for (int px = 0; px < 120; ++px) {
            if (check_u(px)) { in_any_u = true; break; }
        }
    }
    uint32_t mask = 0;
    for (int k = 0; k < 25; ++k) mask |= (1U << X[k]);
    dist = __builtin_popcount(mask);
}

static void run_prime(int p) {
    auto t0 = std::chrono::steady_clock::now();
    std::cout << "=== Prime p = " << p << " ===\n";
    if (p == 2) {
        int tot = 0, out_u = 0, out_u_lat = 0, max_dist = 0;
        for (int mask = 1; mask < (1 << 14); ++mask) {
            int X[25] = {};
            for (int a = 0; a < 14; ++a) if ((mask >> a) & 1)
                for (int k = 0; k < 25; ++k) X[k] ^= (B14[a][k] & 1);
            int s0 = 0;
            for (int t = 0; t < 5; ++t) s0 ^= X[LINES[0][t]];
            bool ok = true;
            for (int m = 1; m < 12; ++m) {
                int sm = 0;
                for (int t = 0; t < 5; ++t) sm ^= X[LINES[m][t]];
                if (sm != s0) { ok = false; break; }
            }
            if (!ok) continue;
            int A[4][4];
            for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) A[r][c] = X[(r+1)*5+(c+1)];
            if (det4_mod(A, 2) != 0) continue;
            ++tot;
            bool in_lat, in_4475, in_any_u; int dist;
            classify_X(X, 2, in_lat, in_4475, in_any_u, dist);
            if (!in_lat && !in_4475) ++out_u_lat;
            if (!in_lat && !in_any_u) ++out_u;
            if (dist > max_dist) max_dist = dist;
        }
        std::cout << "p=2 tot=" << tot << " out_lat_U44_75=" << out_u_lat << " out_lat_allU=" << out_u << " max_dist=" << max_dist << "\n";
        return;
    }

    // Build all p^4 zero-sum rows bucketed by S2
    struct Row { std::array<int, 5> v; };
    std::vector<std::vector<Row>> buckets(p);
    // For fast lookup of whether a row is in bucket S2 (and has sum=0): row is valid iff sum==0 and s2==S2.
    // Even simpler: compute sqrts mod p
    std::vector<std::vector<int>> sqrts(p);
    for (int x = 0; x < p; ++x) sqrts[(x * x) % p].push_back(x);
    int inv2 = (p + 1) / 2;

    std::array<int, 5> cur{};
    auto gen_rows = [&](auto& self, int idx, int s1, int s2) -> void {
        if (idx == 4) {
            cur[4] = (p - s1) % p;
            int ns2 = (s2 + cur[4] * cur[4]) % p;
            buckets[ns2].push_back({cur});
            return;
        }
        for (int x = 0; x < p; ++x) {
            cur[idx] = x;
            self(self, idx + 1, (s1 + x) % p, (s2 + x * x) % p);
        }
    };
    gen_rows(gen_rows, 0, 0, 0);

    long long grand_tot = 0, grand_out_lat_u4475 = 0, grand_out_allU = 0, grand_out_j11 = 0;
    long long grand_in_deg_jlt11 = 0;
    int max_dist_out = 0;
    std::array<int, 25> sample_out_j11{};
    bool has_sample = false;

    for (int S2 = 0; S2 < p; ++S2) {
        const auto& B = buckets[S2];
        int nb = (int)B.size();
        long long tot = 0, out_4475 = 0, out_all = 0, out_j11 = 0, in_deg_sing = 0;
        for (int i0 = 0; i0 < nb; ++i0) {
            const auto& r0 = B[i0].v;
            for (int i1 = 0; i1 < nb; ++i1) {
                const auto& r1 = B[i1].v;
                for (int i2 = 0; i2 < nb; ++i2) {
                    const auto& r2 = B[i2].v;
                    int cands[5][2], ncand[5];
                    bool poss = true;
                    for (int j = 0; j < 5; ++j) {
                        int A = (r0[j] + r1[j] + r2[j]) % p;
                        int Q = (r0[j]*r0[j] + r1[j]*r1[j] + r2[j]*r2[j]) % p;
                        int disc = (2 * S2 - 2 * Q - A * A) % p;
                        if (disc < 0) disc += p;
                        const auto& sq = sqrts[disc];
                        if (sq.empty()) { poss = false; break; }
                        ncand[j] = (int)sq.size();
                        for (int k = 0; k < ncand[j]; ++k) {
                            // 2x + A = sq[k] => x = (sq[k] - A) * inv2
                            cands[j][k] = (((sq[k] - A + p) % p) * inv2) % p;
                        }
                    }
                    if (!poss) continue;
                    // Enumerate product over j=0..4 (<= 32)
                    int r3[5], r4[5];
                    for (int a0 = 0; a0 < ncand[0]; ++a0) { r3[0] = cands[0][a0]; r4[0] = (p - (r0[0]+r1[0]+r2[0]+r3[0])%p)%p;
                    for (int a1 = 0; a1 < ncand[1]; ++a1) { r3[1] = cands[1][a1]; r4[1] = (p - (r0[1]+r1[1]+r2[1]+r3[1])%p)%p;
                    for (int a2 = 0; a2 < ncand[2]; ++a2) { r3[2] = cands[2][a2]; r4[2] = (p - (r0[2]+r1[2]+r2[2]+r3[2])%p)%p;
                    for (int a3 = 0; a3 < ncand[3]; ++a3) { r3[3] = cands[3][a3]; r4[3] = (p - (r0[3]+r1[3]+r2[3]+r3[3])%p)%p;
                    for (int a4 = 0; a4 < ncand[4]; ++a4) { r3[4] = cands[4][a4]; r4[4] = (p - (r0[4]+r1[4]+r2[4]+r3[4])%p)%p;
                        if ((r3[0]+r3[1]+r3[2]+r3[3]+r3[4]) % p != 0) continue;
                        if ((r0[0]+r1[1]+r2[2]+r3[3]+r4[4]) % p != 0) continue;
                        if ((r0[4]+r1[3]+r2[2]+r3[1]+r4[0]) % p != 0) continue;
                        if ((r3[0]*r3[0]+r3[1]*r3[1]+r3[2]*r3[2]+r3[3]*r3[3]+r3[4]*r3[4]) % p != S2) continue;
                        if ((r4[0]*r4[0]+r4[1]*r4[1]+r4[2]*r4[2]+r4[3]*r4[3]+r4[4]*r4[4]) % p != S2) continue;
                        int d0 = (r0[0]*r0[0]+r1[1]*r1[1]+r2[2]*r2[2]+r3[3]*r3[3]+r4[4]*r4[4]) % p;
                        if (d0 != S2) continue;
                        int d1 = (r0[4]*r0[4]+r1[3]*r1[3]+r2[2]*r2[2]+r3[1]*r3[1]+r4[0]*r4[0]) % p;
                        if (d1 != S2) continue;
                        int X[25];
                        for (int j = 0; j < 5; ++j) {
                            X[0*5+j] = r0[j]; X[1*5+j] = r1[j]; X[2*5+j] = r2[j];
                            X[3*5+j] = r3[j]; X[4*5+j] = r4[j];
                        }
                        int A4[4][4];
                        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) A4[r][c] = X[(r+1)*5+(c+1)];
                        if (det4_mod(A4, p) != 0) continue;
                        bool nonzero = false;
                        for (int k = 0; k < 25; ++k) if (X[k]) { nonzero = true; break; }
                        if (!nonzero) continue;
                        ++tot;
                        bool in_lat, in_4475, in_any_u; int dist;
                        classify_X(X, p, in_lat, in_4475, in_any_u, dist);
                        int rk = jrank11_mod(X, p);
                        if (!in_lat && !in_4475) {
                            ++out_4475;
                            if (!in_any_u) {
                                ++out_all;
                                if (dist > max_dist_out) max_dist_out = dist;
                                if (rk == 11) {
                                    ++out_j11;
                                    if (!has_sample) {
                                        has_sample = true;
                                        for (int k = 0; k < 25; ++k) sample_out_j11[k] = X[k];
                                    }
                                }
                            }
                        } else {
                            if (rk < 11) ++in_deg_sing;
                        }
                    }}}}}
                }
            }
        }
        std::cout << "  S2=" << S2 << " tot=" << tot << " out_4475=" << out_4475
                  << " out_allU=" << out_all << " out_j11=" << out_j11
                  << " in_deg_sing=" << in_deg_sing << "\n";
        grand_tot += tot; grand_out_lat_u4475 += out_4475; grand_out_allU += out_all;
        grand_out_j11 += out_j11; grand_in_deg_jlt11 += in_deg_sing;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Summary p=" << p << " (" << dt << "s): tot=" << grand_tot
              << " out_4475=" << grand_out_lat_u4475 << " out_allU=" << grand_out_allU
              << " out_j11=" << grand_out_j11 << " in_deg_sing=" << grand_in_deg_jlt11
              << " max_dist_out=" << max_dist_out << "\n";
    if (has_sample) {
        std::cout << "  SAMPLE_OUT_J11:";
        for (int k = 0; k < 25; ++k) std::cout << " " << sample_out_j11[k];
        std::cout << "\n";
    }
}

int main() {
    for (int a = 0; a < 14; ++a) for (int k = 0; k < 25; ++k) std::cin >> B14[a][k];
    for (int m = 0; m < 12; ++m) for (int t = 0; t < 5; ++t) std::cin >> LINES[m][t];
    for (int li = 0; li < 8; ++li) for (int k = 0; k < 25; ++k) std::cin >> LATINS[li][k];
    for (int px = 0; px < 120; ++px) for (int i = 0; i < 5; ++i) std::cin >> S5[px][i];
    int p;
    while (std::cin >> p) run_prime(p);
    return 0;
}
