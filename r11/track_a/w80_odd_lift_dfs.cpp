#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace std;
using i64 = long long;
using i128 = __int128_t;

static const int LINES[12][5] = {
    {0,1,2,3,4}, {5,6,7,8,9}, {10,11,12,13,14}, {15,16,17,18,19}, {20,21,22,23,24},
    {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24},
    {0,6,12,18,24}, {4,8,12,16,20}
};

static vector<array<int, 25>> B14;
static vector<array<int, 25>> LATINS;
static vector<array<int, 5>> S5;

static i64 modp(i64 x, i64 m) {
    i64 r = x % m;
    return r < 0 ? r + m : r;
}

static i64 powmod(i64 a, i64 e, i64 m) {
    i64 r = 1;
    a = modp(a, m);
    while (e > 0) {
        if (e & 1) r = (i128)r * a % m;
        a = (i128)a * a % m;
        e >>= 1;
    }
    return r;
}

// Compute modular inverse mod p^k using extended gcd
static i64 invmod(i64 a, i64 m) {
    a = modp(a, m);
    i64 t = 0, newt = 1, r = m, newr = a;
    while (newr != 0) {
        i64 q = r / newr;
        i64 tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    return t < 0 ? t + m : t;
}

static i128 det4_128(i128 M[4][4]) {
    i128 res = 0;
    int p[4] = {0,1,2,3};
    do {
        int inv = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = i+1; j < 4; ++j)
                if (p[i] > p[j]) ++inv;
        i128 term = M[0][p[0]] * M[1][p[1]] * M[2][p[2]] * M[3][p[3]];
        res += (inv % 2 == 0) ? term : -term;
    } while (next_permutation(p, p+4));
    return res;
}

static i128 det_M_128(const i64 X[5][5]) {
    i128 M[4][4];
    for (int a = 0; a < 4; ++a) {
        i128 acc = 0;
        for (int b = 0; b < 4; ++b) {
            acc += X[a][b] - X[a+1][b];
            M[a][b] = acc;
        }
    }
    return det4_128(M);
}

static bool is_in_latin_or_u44_u75(const i64 Xf[25], i64 mod) {
    for (const auto& L : LATINS) {
        i64 sym_val[5];
        bool seen[5] = {false,false,false,false,false};
        bool ok = true;
        for (int k = 0; k < 25; ++k) {
            int s = L[k];
            i64 v = modp(Xf[k], mod);
            if (!seen[s]) { seen[s] = true; sym_val[s] = v; }
            else if (sym_val[s] != v) { ok = false; break; }
        }
        if (ok) return true;
    }
    for (int px : {44, 75}) {
        const auto& pi = S5[px];
        bool ok = true;
        for (int i = 0; i < 5 && ok; ++i)
            for (int j = i+1; j < 5; ++j) {
                if (modp(Xf[pi[i]*5 + j] - Xf[pi[j]*5 + i], mod) != 0) { ok = false; break; }
            }
        if (ok) return true;
    }
    return false;
}

static array<i64, 14> solve_u_from_X(const array<int, 25>& Xf, int p) {
    i64 A[25][15];
    for (int t = 0; t < 25; ++t) {
        for (int a = 0; a < 14; ++a) A[t][a] = modp(B14[a][t], p);
        A[t][14] = modp(Xf[t], p);
    }
    int r = 0;
    for (int c = 0; c < 14; ++c) {
        int piv = -1;
        for (int i = r; i < 25; ++i) if (A[i][c] != 0) { piv = i; break; }
        if (piv < 0) continue;
        for (int j = c; j < 15; ++j) swap(A[r][j], A[piv][j]);
        i64 inv = invmod(A[r][c], p);
        for (int j = c; j < 15; ++j) A[r][j] = A[r][j] * inv % p;
        for (int i = 0; i < 25; ++i) if (i != r && A[i][c] != 0) {
            i64 f = A[i][c];
            for (int j = c; j < 15; ++j) A[i][j] = modp(A[i][j] - f * A[r][j], p);
        }
        ++r;
    }
    array<i64, 14> u{};
    for (int i = 0; i < 14; ++i) u[i] = A[i][14];
    return u;
}

// Lift u_k -> u_{k+1} mod p^(k+1) using 30 exact eqs + du[i0]=0
static vector<array<i64, 14>> lift_step(const array<i64, 14>& u, int i0, int p, int k) {
    i64 pk = 1; for (int i = 0; i < k; ++i) pk *= p;
    i64 pk1 = pk * p;
    i64 Xf[25] = {0};
    for (int a = 0; a < 14; ++a) for (int t = 0; t < 25; ++t) Xf[t] += u[a] * B14[a][t];
    i64 Xm[5][5];
    for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) Xm[r][c] = Xf[r*5+c];
    i64 d01 = 0; for (int r = 0; r < 5; ++r) d01 += Xm[r][0] * Xm[r][1];
    i64 k0 = -d01;
    i64 s0 = 0; for (int t = 0; t < 5; ++t) s0 += Xf[LINES[0][t]] * Xf[LINES[0][t]];

    // Up to 38 linear rows in 15 cols
    vector<array<int, 15>> M;
    {
        array<int, 15> rf{}; rf[i0] = 1; M.push_back(rf);
    }
    for (int li = 1; li < 12; ++li) {
        i64 sl = 0; for (int t = 0; t < 5; ++t) sl += Xf[LINES[li][t]] * Xf[LINES[li][t]];
        i64 val = sl - s0;
        if (val % pk != 0) return {};
        array<int, 15> row{};
        row[14] = (int)modp(-(val / pk), p);
        for (int a = 0; a < 14; ++a) {
            i64 dv = 0;
            for (int t = 0; t < 5; ++t) {
                dv += Xf[LINES[li][t]] * B14[a][LINES[li][t]] - Xf[LINES[0][t]] * B14[a][LINES[0][t]];
            }
            row[a] = (int)modp(2 * dv, p);
        }
        M.push_back(row);
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = i; j < 5; ++j) {
            if (i == 0 && j == 1) continue;
            i64 dij = 0; for (int r = 0; r < 5; ++r) dij += Xm[r][i] * Xm[r][j];
            i64 f = (i == j) ? 4 : -1;
            i64 val = dij - f * k0;
            if (val % pk != 0) return {};
            array<int, 15> row{};
            row[14] = (int)modp(-(val / pk), p);
            for (int a = 0; a < 14; ++a) {
                i64 dc = 0, dk0 = 0;
                for (int r = 0; r < 5; ++r) {
                    dc += Xm[r][i]*B14[a][r*5+j] + B14[a][r*5+i]*Xm[r][j];
                    dk0 -= Xm[r][0]*B14[a][r*5+1] + B14[a][r*5+0]*Xm[r][1];
                }
                row[a] = (int)modp(dc - f * dk0, p);
            }
            M.push_back(row);
        }
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = i; j < 5; ++j) {
            i64 dij = 0; for (int r = 0; r < 5; ++r) dij += Xm[i][r] * Xm[j][r];
            i64 f = (i == j) ? 4 : -1;
            i64 val = dij - f * k0;
            if (val % pk != 0) return {};
            array<int, 15> row{};
            row[14] = (int)modp(-(val / pk), p);
            for (int a = 0; a < 14; ++a) {
                i64 dr = 0, dk0 = 0;
                for (int r = 0; r < 5; ++r) {
                    dr += Xm[i][r]*B14[a][j*5+r] + B14[a][i*5+r]*Xm[j][r];
                    dk0 -= Xm[r][0]*B14[a][r*5+1] + B14[a][r*5+0]*Xm[r][1];
                }
                row[a] = (int)modp(dr - f * dk0, p);
            }
            M.push_back(row);
        }
    }
    i128 dM0 = det_M_128(Xm);
    i128 val_det = dM0 + (i128)25 * k0 * k0;
    if (val_det % pk != 0) return {};
    {
        array<int, 15> row{};
        row[14] = (int)modp((i64)(-(val_det / pk) % p), p);
        for (int a = 0; a < 14; ++a) {
            i64 X1m[5][5];
            for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) X1m[r][c] = Xm[r][c] + pk * B14[a][r*5+c];
            i128 dd = (det_M_128(X1m) - dM0) / pk;
            i64 dk0 = 0; for (int r = 0; r < 5; ++r) dk0 -= Xm[r][0]*B14[a][r*5+1] + B14[a][r*5+0]*Xm[r][1];
            i128 c = dd + (i128)50 * k0 * dk0;
            row[a] = (int)modp((i64)(c % p), p);
        }
        M.push_back(row);
    }

    int nr = (int)M.size();
    int pivc[14]; int rk = 0;
    for (int c = 0; c < 14; ++c) {
        int piv = -1;
        for (int r = rk; r < nr; ++r) if (M[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        swap(M[rk], M[piv]);
        i64 inv = invmod(M[rk][c], p);
        for (int j = c; j < 15; ++j) M[rk][j] = (int)((i64)M[rk][j] * inv % p);
        for (int r = 0; r < nr; ++r) if (r != rk && M[r][c] != 0) {
            int f = M[r][c];
            for (int j = c; j < 15; ++j) M[r][j] = (int)modp(M[r][j] - (i64)f * M[rk][j], p);
        }
        pivc[rk++] = c;
    }
    for (int r = rk; r < nr; ++r) if (M[r][14] != 0) return {};

    bool is_p[14] = {false};
    for (int r = 0; r < rk; ++r) is_p[pivc[r]] = true;
    vector<int> frees;
    for (int c = 0; c < 14; ++c) if (!is_p[c]) frees.push_back(c);

    int part[14] = {0};
    for (int r = 0; r < rk; ++r) part[pivc[r]] = M[r][14];
    vector<array<int, 14>> basis;
    for (int fc : frees) {
        array<int, 14> bv{}; bv[fc] = 1;
        for (int r = 0; r < rk; ++r) bv[pivc[r]] = (int)modp(-M[r][fc], p);
        basis.push_back(bv);
    }
    int nb = (int)basis.size();
    // Cap enumeration if nb is huge (only return up to 512 random/first branches if nb >= 4!)
    vector<array<i64, 14>> out;
    i64 tot = 1;
    bool cap = false;
    for (int i = 0; i < nb; ++i) {
        if (tot > 5000 / p) { cap = true; break; }
        tot *= p;
    }
    if (!cap) {
        for (i64 m = 0; m < tot; ++m) {
            i64 tmp = m;
            array<i64, 14> un;
            for (int t = 0; t < 14; ++t) un[t] = part[t];
            for (int b = 0; b < nb; ++b) {
                int c = (int)(tmp % p); tmp /= p;
                if (c) for (int t = 0; t < 14; ++t) un[t] += c * basis[b][t];
            }
            for (int t = 0; t < 14; ++t) un[t] = (u[t] + pk * modp(un[t], p)) % pk1;
            out.push_back(un);
        }
    } else {
        mt19937_64 rng(12345 + k);
        for (int s = 0; s < 512; ++s) {
            array<i64, 14> un;
            for (int t = 0; t < 14; ++t) un[t] = part[t];
            for (int b = 0; b < nb; ++b) {
                int c = (int)(rng() % p);
                if (c) for (int t = 0; t < 14; ++t) un[t] += c * basis[b][t];
            }
            for (int t = 0; t < 14; ++t) un[t] = (u[t] + pk * modp(un[t], p)) % pk1;
            out.push_back(un);
        }
    }
    return out;
}

// Compute 11x14 SNF valuations mod p^14
static int snf11_emax(const array<i64, 14>& u, int p, vector<int>& diag_out) {
    int E = 12;
    i64 Mmod = 1; for (int i = 0; i < E; ++i) Mmod *= p;
    i64 Xf[25] = {0};
    for (int a = 0; a < 14; ++a) for (int t = 0; t < 25; ++t) Xf[t] += u[a] * B14[a][t];
    i64 A[11][14];
    int r_idx = 0;
    for (int li : {10, 11}) {
        for (int a = 0; a < 14; ++a) {
            i64 dv = 0;
            for (int t = 0; t < 5; ++t) dv += Xf[LINES[li][t]] * B14[a][LINES[li][t]] - Xf[LINES[0][t]] * B14[a][LINES[0][t]];
            A[r_idx][a] = modp(2 * dv, Mmod);
        }
        ++r_idx;
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = i+1; j < 5; ++j) {
            if (i == 0 && j == 1) continue;
            for (int a = 0; a < 14; ++a) {
                i64 c = 0;
                for (int r = 0; r < 5; ++r) {
                    c += Xf[r*5+i]*B14[a][r*5+j] + B14[a][r*5+i]*Xf[r*5+j]
                       - Xf[r*5+0]*B14[a][r*5+1] - B14[a][r*5+0]*Xf[r*5+1];
                }
                A[r_idx][a] = modp(c, Mmod);
            }
            ++r_idx;
        }
    }
    auto vp = [&](i64 x) {
        x = modp(x, Mmod);
        if (x == 0) return E;
        int v = 0;
        while (x % p == 0) { x /= p; ++v; }
        return v;
    };
    diag_out.clear();
    int emax = 0;
    for (int k = 0; k < 11; ++k) {
        int v = E, bi = -1, bj = -1;
        while (true) {
            v = E; bi = -1; bj = -1;
            for (int i = k; i < 11; ++i)
                for (int j = k; j < 14; ++j) {
                    int tv = vp(A[i][j]);
                    if (tv < v) { v = tv; bi = i; bj = j; if (v == 0) break; }
                }
            if (bi < 0) { diag_out.push_back(E); return E; }
            for (int j = k; j < 14; ++j) swap(A[k][j], A[bi][j]);
            for (int i = 0; i < 11; ++i) swap(A[i][k], A[i][bj]);
            i64 pv = 1; for (int t = 0; t < v; ++t) pv *= p;
            i64 unit = modp(A[k][k] / pv, Mmod);
            i64 invu = invmod(unit, Mmod);
            for (int j = k; j < 14; ++j) A[k][j] = (i128)A[k][j] * invu % Mmod;
            for (int i = k+1; i < 11; ++i) {
                i64 q = modp(A[i][k] / pv, Mmod);
                if (q) for (int j = k; j < 14; ++j) A[i][j] = modp(A[i][j] - (i128)q * A[k][j], Mmod);
            }
            for (int j = k+1; j < 14; ++j) {
                i64 q = modp(A[k][j] / pv, Mmod);
                if (q) for (int i = k; i < 11; ++i) A[i][j] = modp(A[i][j] - (i128)q * A[i][k], Mmod);
            }
            bool done = true;
            for (int i = k+1; i < 11; ++i) if (A[i][k] != 0) done = false;
            for (int j = k+1; j < 14; ++j) if (A[k][j] != 0) done = false;
            if (done) break;
        }
        diag_out.push_back(v);
        emax = max(emax, v);
    }
    return emax;
}

int main() {
    int n_lat, n_s5;
    if (!(cin >> n_lat >> n_s5)) return 0;
    B14.resize(14);
    for (int a = 0; a < 14; ++a) for (int k = 0; k < 25; ++k) cin >> B14[a][k];
    LATINS.resize(n_lat);
    for (int i = 0; i < n_lat; ++i) for (int k = 0; k < 25; ++k) cin >> LATINS[i][k];
    S5.resize(n_s5);
    for (int i = 0; i < n_s5; ++i) for (int j = 0; j < 5; ++j) cin >> S5[i][j];

    map<int, vector<pair<array<i64, 14>, int>>> pts_by_p;
    string tag;
    while (cin >> tag) {
        if (tag == "PT") {
            int p; cin >> p;
            array<int, 25> Xf{};
            for (int t = 0; t < 25; ++t) cin >> Xf[t];
            auto u = solve_u_from_X(Xf, p);
            int i0 = 0; while (i0 < 14 && u[i0] == 0) ++i0;
            i64 inv = invmod(u[i0], p);
            for (int a = 0; a < 14; ++a) u[a] = u[a] * inv % p;
            pts_by_p[p].push_back({u, i0});
        } else {
            string dummy; getline(cin, dummy);
        }
    }

    for (auto& [p, pts] : pts_by_p) {
        cout << "=== Audit p=" << p << " (" << pts.size() << " F_p pts) ===\n" << flush;
        // Target k_lift: enough so p^k_lift > 1000 and k_lift >= 4 (for p=3: 7, p=5: 5, p=7: 4, p>=11: 4)
        int k_tgt = (p == 3) ? 7 : ((p == 5) ? 5 : ((p == 11) ? 8 : 4));
        i64 pk_tgt = 1; for (int i = 0; i < k_tgt; ++i) pk_tgt *= p;
        int n_wit = 0;
        set<int> k_classes;
        int max_k_reached = 1;
        int max_dist_reached = 0;

        for (size_t idx = 0; idx < pts.size(); ++idx) {
            // DFS up to k_tgt
            struct Node { int k; array<i64, 14> u; };
            vector<Node> stk;
            stk.push_back({1, pts[idx].first});
            int i0 = pts[idx].second;
            int nodes = 0;
            while (!stk.empty() && nodes < 3000) {
                auto [k, u] = stk.back(); stk.pop_back();
                ++nodes;
                max_k_reached = max(max_k_reached, k);
                if (k == k_tgt) {
                    i64 Xf[25] = {0};
                    for (int a = 0; a < 14; ++a) for (int t = 0; t < 25; ++t) Xf[t] += u[a] * B14[a][t];
                    if (!is_in_latin_or_u44_u75(Xf, pk_tgt)) {
                        vector<int> diag;
                        int emax = snf11_emax(u, p, diag);
                        i64 mcert = 1; for (int i = 0; i < k - emax; ++i) mcert *= p;
                        if (k >= 2 * emax + 1 && mcert >= 25) {
                            set<i64> vals;
                            for (int t = 0; t < 25; ++t) vals.insert(modp(Xf[t], mcert));
                            int dist = (int)vals.size();
                            max_dist_reached = max(max_dist_reached, dist);
                            if (dist == 25 && !is_in_latin_or_u44_u75(Xf, mcert)) {
                                i64 d01 = 0; for (int r = 0; r < 5; ++r) d01 += Xf[r*5+0]*Xf[r*5+1];
                                int kv = (int)modp(-d01, p*p);
                                if (k_classes.find(kv) == k_classes.end()) {
                                    k_classes.insert(kv);
                                    cout << "  WITNESS p=" << p << " k=" << k << " emax=" << emax << " k_mod_p2=" << kv << " u=[";
                                    for (int a = 0; a < 14; ++a) cout << u[a] << (a<13?",":"");
                                    cout << "]\n" << flush;
                                }
                                ++n_wit;
                                if (n_wit >= 12 && k_classes.size() >= 2) break;
                                break;
                            }
                        }
                    }
                    continue;
                }
                auto nx = lift_step(u, i0, p, k);
                // Shuffle/reverse so outside branches are explored
                for (const auto& un : nx) stk.push_back({k+1, un});
            }
            if (n_wit >= 20) break;
        }
        cout << "  SUMMARY p=" << p << " max_k=" << max_k_reached << " max_dist=" << max_dist_reached
             << " n_wit=" << n_wit << " n_k_mod_p2_classes=" << k_classes.size() << "\n" << flush;
    }
    return 0;
}
