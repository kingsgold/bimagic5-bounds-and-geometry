// Round 2 Track D: Exact F_p point counter and 25-distinct threshold finder for inv_5_minus (P^6).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

static int mod_pow(int64_t a, int64_t e, int p) {
    int64_t r = 1;
    a %= p;
    if (a < 0) a += p;
    while (e) {
        if (e & 1) r = (r * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return (int)r;
}

static bool is_prime(int n) {
    if (n < 2) return false;
    for (int d = 2; d * d <= n; ++d) if (n % d == 0) return false;
    return true;
}

int main(int argc, char** argv) {
    int p_max = 109;
    if (argc >= 2) p_max = std::atoi(argv[1]);

    // Exact 7-dim basis B (u0..u2 in p15=+1, u3..u6 in p15=-1) from explore_inv5.py:
    static constexpr int B[7][25] = {
        { 0, 0, 1,-1, 0,  1, 0,-1, 0, 0, -1, 1, 0, 1,-1,  0, 0,-1, 0, 1,  0,-1, 1, 0, 0},
        { 0, 1, 0,-1, 0,  1, 0, 0, 0,-1,  0, 0, 0, 0, 0, -1, 0, 0, 0, 1,  0,-1, 0, 1, 0},
        { 1, 0, 0,-2, 1,  2,-1, 0,-1, 0, -4, 4, 0, 4,-4,  0,-1, 0,-1, 2,  1,-2, 0, 0, 1},
        { 0, 0, 0,-1, 1,  1,-1, 0, 0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 1,-1, -1, 1, 0, 0, 0},
        { 0, 0,-1, 0, 1,  0,-1, 1, 0, 0,  1, 1, 0,-1,-1,  0, 0,-1, 1, 0, -1, 0, 1, 0, 0},
        { 0,-1, 0, 0, 1,  0,-1, 0, 0, 1,  2, 2, 0,-2,-2, -1, 0, 0, 1, 0, -1, 0, 0, 1, 0},
        {-1, 0, 0, 0, 1,  0,-1, 0, 1, 0,  2, 2, 0,-2,-2,  0,-1, 0, 1, 0, -1, 0, 0, 0, 1},
    };
    static constexpr int LINES[12][5] = {
        {0,1,2,3,4},{5,6,7,8,9},{10,11,12,13,14},{15,16,17,18,19},{20,21,22,23,24},
        {0,5,10,15,20},{1,6,11,16,21},{2,7,12,17,22},{3,8,13,18,23},{4,9,14,19,24},
        {0,6,12,18,24},{4,8,12,16,20}
    };

    // Build integer symmetric matrices E1, E2, E3, O1, O2
    // E1 = R0+R3-2*R2, E2 = C0+C1-2*C2, E3 = D0-R2, O1 = R0-R3, O2 = C0-C1
    int E[3][7][7]{};
    int O[2][7][7]{};
    auto build_mat = [&](int M[7][7], const std::vector<std::pair<int, int>>& combo) {
        for (int a = 0; a < 7; ++a) {
            for (int b = a; b < 7; ++b) {
                int val = 0;
                for (auto [li, coeff] : combo) {
                    int s = 0;
                    for (int k = 0; k < 5; ++k) s += B[a][LINES[li][k]] * B[b][LINES[li][k]];
                    val += coeff * s;
                }
                M[a][b] = M[b][a] = val;
            }
        }
    };
    build_mat(E[0], {{0,1},{3,1},{2,-2}});
    build_mat(E[1], {{5,1},{6,1},{7,-2}});
    build_mat(E[2], {{10,1},{2,-1}});
    build_mat(O[0], {{0,1},{3,-1}});
    build_mat(O[1], {{5,1},{6,-1}});

    for (int p = 3; p <= p_max; ++p) {
        if (!is_prime(p)) continue;
        auto t0 = std::chrono::steady_clock::now();

        std::vector<std::vector<int>> sqrts(p);
        for (int x = 0; x < p; ++x) sqrts[(x * x) % p].push_back(x);

        int proj_pts = 0, dist25_pts = 0, max_dist = 0;
        std::array<int, 25> witness{};

        auto eval_plus = [&](int k, int u0, int u1, int u2) -> int {
            int u[3] = {u0, u1, u2};
            int64_t s = 0;
            for (int i = 0; i < 3; ++i) {
                s += (int64_t)u[i] * u[i] * E[k][i][i];
                for (int j = i + 1; j < 3; ++j) s += 2LL * u[i] * u[j] * E[k][i][j];
            }
            int r = (int)(s % p);
            return r < 0 ? r + p : r;
        };
        auto eval_minus = [&](int k, int u3, int u4, int u5, int u6) -> int {
            int w[4] = {u3, u4, u5, u6};
            int64_t s = 0;
            for (int i = 0; i < 4; ++i) {
                s += (int64_t)w[i] * w[i] * E[k][3 + i][3 + i];
                for (int j = i + 1; j < 4; ++j) s += 2LL * w[i] * w[j] * E[k][3 + i][3 + j];
            }
            int r = (int)(s % p);
            return r < 0 ? r + p : r;
        };

        auto record_pt = [&](const int u[7]) {
            proj_pts++;
            int g[25];
            int seen[256]{};
            int dc = 0;
            if (p <= 256) {
                for (int c = 0; c < 25; ++c) {
                    int s = 0;
                    for (int k = 0; k < 7; ++k) s += u[k] * B[k][c];
                    s %= p; if (s < 0) s += p;
                    g[c] = s;
                    if (!seen[s]) { seen[s] = 1; dc++; }
                }
            } else {
                for (int c = 0; c < 25; ++c) {
                    int s = 0;
                    for (int k = 0; k < 7; ++k) s += u[k] * B[k][c];
                    s %= p; if (s < 0) s += p;
                    g[c] = s;
                }
                int gs[25]; std::copy(g, g + 25, gs);
                std::sort(gs, gs + 25);
                dc = (int)(std::unique(gs, gs + 25) - gs);
            }
            if (dc > max_dist) max_dist = dc;
            if (dc == 25) {
                if (dist25_pts == 0) std::copy(g, g + 25, witness.begin());
                dist25_pts++;
            }
        };

        // Case w = 0: u_+ in P^2
        for (int lead = 0; lead < 3; ++lead) {
            int u[7]{};
            u[lead] = 1;
            int r1 = (lead < 1) ? p : 1;
            int r2 = (lead < 2) ? p : 1;
            for (int a = 0; a < r1; ++a) {
                if (lead < 1) u[1] = a;
                for (int b = 0; b < r2; ++b) {
                    if (lead < 2) u[2] = b;
                    if (eval_plus(0, u[0], u[1], u[2]) == 0 &&
                        eval_plus(1, u[0], u[1], u[2]) == 0 &&
                        eval_plus(2, u[0], u[1], u[2]) == 0) {
                        record_pt(u);
                    }
                }
            }
        }

        // Case w != 0 in P^3(F_p)
        for (int lead = 0; lead < 4; ++lead) {
            int w[4]{};
            w[lead] = 1;
            int lim1 = (lead < 1) ? p : 1;
            int lim2 = (lead < 2) ? p : 1;
            int lim3 = (lead < 3) ? p : 1;
            for (int w1 = 0; w1 < lim1; ++w1) {
                if (lead < 1) w[1] = w1;
                for (int w2 = 0; w2 < lim2; ++w2) {
                    if (lead < 2) w[2] = w2;
                    for (int w3 = 0; w3 < lim3; ++w3) {
                        if (lead < 3) w[3] = w3;
                        int A[2][3];
                        for (int r = 0; r < 2; ++r) {
                            for (int j = 0; j < 3; ++j) {
                                int64_t s = 0;
                                for (int k = 0; k < 4; ++k) s += (int64_t)O[r][j][3 + k] * w[k];
                                int v = (int)(s % p);
                                A[r][j] = v < 0 ? v + p : v;
                            }
                        }
                        // Compute nullspace of 2x3 matrix A
                        int M[2][3] = {{A[0][0], A[0][1], A[0][2]}, {A[1][0], A[1][1], A[1][2]}};
                        int piv[2]{-1, -1};
                        int rk = 0;
                        for (int c = 0; c < 3 && rk < 2; ++c) {
                            int pr = -1;
                            for (int i = rk; i < 2; ++i) if (M[i][c] != 0) { pr = i; break; }
                            if (pr == -1) continue;
                            if (pr != rk) for (int j = 0; j < 3; ++j) std::swap(M[rk][j], M[pr][j]);
                            int inv = mod_pow(M[rk][c], p - 2, p);
                            for (int j = 0; j < 3; ++j) M[rk][j] = (int)(((int64_t)M[rk][j] * inv) % p);
                            for (int i = 0; i < 2; ++i) {
                                if (i != rk && M[i][c] != 0) {
                                    int f = M[i][c];
                                    for (int j = 0; j < 3; ++j) {
                                        M[i][j] = (int)((M[i][j] - (int64_t)f * M[rk][j]) % p);
                                        if (M[i][j] < 0) M[i][j] += p;
                                    }
                                }
                            }
                            piv[rk++] = c;
                        }
                        int Bv[3] = {eval_minus(0, w[0], w[1], w[2], w[3]),
                                     eval_minus(1, w[0], w[1], w[2], w[3]),
                                     eval_minus(2, w[0], w[1], w[2], w[3])};

                        if (rk == 2) {
                            int fc = 3 - piv[0] - piv[1];
                            int v[3]{0, 0, 0};
                            v[fc] = 1;
                            v[piv[0]] = (p - M[0][fc]) % p;
                            v[piv[1]] = (p - M[1][fc]) % p;
                            int Av[3] = {eval_plus(0, v[0], v[1], v[2]),
                                         eval_plus(1, v[0], v[1], v[2]),
                                         eval_plus(2, v[0], v[1], v[2])};
                            int k0 = -1;
                            for (int k = 0; k < 3; ++k) if (Av[k] != 0) { k0 = k; break; }
                            if (k0 == -1) {
                                if (Bv[0] == 0 && Bv[1] == 0 && Bv[2] == 0) {
                                    for (int lam = 0; lam < p; ++lam) {
                                        int u[7] = {(int)((1LL*lam*v[0])%p), (int)((1LL*lam*v[1])%p), (int)((1LL*lam*v[2])%p),
                                                    w[0], w[1], w[2], w[3]};
                                        record_pt(u);
                                    }
                                }
                            } else {
                                int rhs = (int)(((int64_t)(p - Bv[k0]) * mod_pow(Av[k0], p - 2, p)) % p);
                                if (!sqrts[rhs].empty() &&
                                    ((int64_t)rhs * Av[0] + Bv[0]) % p == 0 &&
                                    ((int64_t)rhs * Av[1] + Bv[1]) % p == 0 &&
                                    ((int64_t)rhs * Av[2] + Bv[2]) % p == 0) {
                                    for (int lam : sqrts[rhs]) {
                                        int u[7] = {(int)((1LL*lam*v[0])%p), (int)((1LL*lam*v[1])%p), (int)((1LL*lam*v[2])%p),
                                                    w[0], w[1], w[2], w[3]};
                                        record_pt(u);
                                    }
                                }
                            }
                        } else if (rk == 1) {
                            int ns[2][3]{};
                            int ni = 0;
                            for (int fc = 0; fc < 3; ++fc) {
                                if (fc == piv[0]) continue;
                                ns[ni][fc] = 1;
                                ns[ni][piv[0]] = (p - M[0][fc]) % p;
                                ni++;
                            }
                            for (int s = 0; s < p; ++s) {
                                for (int t = 0; t < p; ++t) {
                                    int u0 = (s * ns[0][0] + t * ns[1][0]) % p;
                                    int u1 = (s * ns[0][1] + t * ns[1][1]) % p;
                                    int u2 = (s * ns[0][2] + t * ns[1][2]) % p;
                                    if ((eval_plus(0, u0, u1, u2) + Bv[0]) % p == 0 &&
                                        (eval_plus(1, u0, u1, u2) + Bv[1]) % p == 0 &&
                                        (eval_plus(2, u0, u1, u2) + Bv[2]) % p == 0) {
                                        int u[7] = {u0, u1, u2, w[0], w[1], w[2], w[3]};
                                        record_pt(u);
                                    }
                                }
                            }
                        } else {
                            for (int u0 = 0; u0 < p; ++u0)
                            for (int u1 = 0; u1 < p; ++u1)
                            for (int u2 = 0; u2 < p; ++u2) {
                                if ((eval_plus(0, u0, u1, u2) + Bv[0]) % p == 0 &&
                                    (eval_plus(1, u0, u1, u2) + Bv[1]) % p == 0 &&
                                    (eval_plus(2, u0, u1, u2) + Bv[2]) % p == 0) {
                                    int u[7] = {u0, u1, u2, w[0], w[1], w[2], w[3]};
                                    record_pt(u);
                                }
                            }
                        }
                    }
                }
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "p=" << p << " #C(F_p)=" << proj_pts << " max_dist=" << max_dist
                  << " dist25_pts=" << dist25_pts << " time=" << dt << "s\n";
    }
    return 0;
}
