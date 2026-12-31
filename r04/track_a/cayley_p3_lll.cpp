#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace std;
using i64 = long long;
using i128 = __int128_t;

struct Term {
    uint8_t e[6];
    i64 c;
};

struct Poly {
    vector<Term> terms;
    int deg;
};

static inline i64 mod_pk(i64 x, i64 pk) {
    i64 r = x % pk;
    return r < 0 ? r + pk : r;
}

static i64 eval_poly_mod_pk(const Poly& f, const i64 K[6], i64 pk) {
    i64 pw[6][9];
    for (int v = 0; v < 6; ++v) {
        pw[v][0] = 1;
        i64 kv = mod_pk(K[v], pk);
        for (int e = 1; e <= f.deg; ++e) {
            pw[v][e] = (i64)((i128)pw[v][e - 1] * kv % pk);
        }
    }
    i64 sum = 0;
    for (const auto& t : f.terms) {
        i64 term = mod_pk(t.c, pk);
        for (int v = 0; v < 6; ++v) {
            if (t.e[v]) term = (i64)((i128)term * pw[v][t.e[v]] % pk);
        }
        sum += term;
        if (sum >= pk) sum -= pk;
    }
    return sum % pk;
}

// Evaluate homogenized polynomial f(x_0..x_5, d) over __int128 (return true iff == 0)
static bool eval_homog_zero_exact(const Poly& f, const i64 v[7]) {
    i128 pw[7][9];
    for (int var = 0; var < 7; ++var) {
        pw[var][0] = 1;
        for (int e = 1; e <= f.deg; ++e) {
            pw[var][e] = pw[var][e - 1] * (i128)v[var];
        }
    }
    i128 sum = 0;
    for (const auto& t : f.terms) {
        int d_sum = t.e[0] + t.e[1] + t.e[2] + t.e[3] + t.e[4] + t.e[5];
        int d_exp = f.deg - d_sum;
        i128 term = (i128)t.c * pw[6][d_exp];
        for (int var = 0; var < 6; ++var) {
            if (t.e[var]) term *= pw[var][t.e[var]];
        }
        sum += term;
    }
    return sum == 0;
}

// Fast 7D LLL using long double (64-bit mantissa, exact for norms < 1e9)
static void lll_7d(i64 B[7][7]) {
    long double mu[7][7];
    long double bs[7][7];
    long double nsq[7];

    auto gs = [&](int up_to) {
        for (int i = up_to; i < 7; ++i) {
            for (int t = 0; t < 7; ++t) bs[i][t] = (long double)B[i][t];
            for (int j = 0; j < i; ++j) {
                long double dot = 0.0L;
                for (int t = 0; t < 7; ++t) dot += (long double)B[i][t] * bs[j][t];
                mu[i][j] = (nsq[j] > 0.0L) ? (dot / nsq[j]) : 0.0L;
                for (int t = 0; t < 7; ++t) bs[i][t] -= mu[i][j] * bs[j][t];
            }
            long double s = 0.0L;
            for (int t = 0; t < 7; ++t) s += bs[i][t] * bs[i][t];
            nsq[i] = s;
        }
    };

    gs(0);
    int k = 1;
    while (k < 7) {
        for (int j = k - 1; j >= 0; --j) {
            if (fabsl(mu[k][j]) > 0.5L) {
                i64 q = llroundl(mu[k][j]);
                if (q != 0) {
                    for (int t = 0; t < 7; ++t) B[k][t] -= q * B[j][t];
                    gs(k);
                }
            }
        }
        if (nsq[k] >= (0.99L - mu[k][k - 1] * mu[k][k - 1]) * nsq[k - 1]) {
            ++k;
        } else {
            for (int t = 0; t < 7; ++t) std::swap(B[k][t], B[k - 1][t]);
            gs(k - 1);
            k = max(1, k - 1);
        }
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int num_swaps;
    if (!(cin >> num_swaps)) return 1;
    // Read polynomial sets indexed by swap_id
    vector<array<Poly, 4>> swap_polys(num_swaps);
    vector<Poly> swap_D(num_swaps);
    for (int s = 0; s < num_swaps; ++s) {
        int ntD, degD;
        cin >> ntD >> degD;
        swap_D[s].deg = degD;
        swap_D[s].terms.resize(ntD);
        for (int i = 0; i < ntD; ++i) {
            for (int v = 0; v < 6; ++v) { int e; cin >> e; swap_D[s].terms[i].e[v] = (uint8_t)e; }
            cin >> swap_D[s].terms[i].c;
        }
        for (int f = 0; f < 4; ++f) {
            int nt, dg;
            cin >> nt >> dg;
            swap_polys[s][f].deg = dg;
            swap_polys[s][f].terms.resize(nt);
            for (int i = 0; i < nt; ++i) {
                for (int v = 0; v < 6; ++v) { int e; cin >> e; swap_polys[s][f].terms[i].e[v] = (uint8_t)e; }
                cin >> swap_polys[s][f].terms[i].c;
            }
        }
    }

    int num_orbits;
    cin >> num_orbits;
    auto t0 = chrono::steady_clock::now();
    i64 total_lattices = 0;
    i64 exact_hits = 0;

    for (int oi = 0; oi < num_orbits; ++oi) {
        int p, swap_id;
        cin >> p >> swap_id;
        i64 K1_base[6];
        for (int i = 0; i < 6; ++i) cin >> K1_base[i];
        i64 ns[2][6];
        for (int t = 0; t < 2; ++t)
            for (int i = 0; i < 6; ++i) cin >> ns[t][i];
        int pivs[4];
        for (int i = 0; i < 4; ++i) cin >> pivs[i];
        i64 J_piv_inv[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) cin >> J_piv_inv[r][c];

        i64 p2 = (i64)p * p;
        i64 p3 = p2 * p;
        const auto& polys = swap_polys[swap_id];
        const auto& Dpoly = swap_D[swap_id];

        double min_norm = 1e18;
        int best_c0 = -1, best_c1 = -1;
        i64 best_vec[7] = {};

        for (int c0 = 0; c0 < p; ++c0) {
            for (int c1 = 0; c1 < p; ++c1) {
                i64 K1[6];
                for (int i = 0; i < 6; ++i) {
                    K1[i] = (K1_base[i] + (i64)p * ((c0 * ns[0][i] + c1 * ns[1][i]) % p)) % p2;
                }
                i64 rhs[4];
                for (int f = 0; f < 4; ++f) {
                    i64 rv = eval_poly_mod_pk(polys[f], K1, p3);
                    rhs[f] = mod_pk(-(rv / p2), p);
                }
                i64 K2[6];
                for (int i = 0; i < 6; ++i) K2[i] = K1[i];
                for (int r = 0; r < 4; ++r) {
                    i64 dv = 0;
                    for (int c = 0; c < 4; ++c) dv += J_piv_inv[r][c] * rhs[c];
                    dv %= p;
                    K2[pivs[r]] = (K1[pivs[r]] + p2 * dv) % p3;
                }

                i64 B[7][7] = {};
                for (int i = 0; i < 6; ++i) B[0][i] = K2[i];
                B[0][6] = 1;
                for (int t = 0; t < 2; ++t)
                    for (int i = 0; i < 6; ++i) B[1 + t][i] = p2 * ns[t][i];
                for (int r = 0; r < 4; ++r)
                    B[3 + r][pivs[r]] = p3;

                lll_7d(B);
                total_lattices++;

                for (int row = 0; row < 7; ++row) {
                    if (B[row][6] == 0) continue;
                    double n2 = 0.0;
                    for (int t = 0; t < 7; ++t) n2 += (double)B[row][t] * (double)B[row][t];
                    double nm = sqrt(n2);
                    if (nm < min_norm) {
                        min_norm = nm;
                        best_c0 = c0;
                        best_c1 = c1;
                        for (int t = 0; t < 7; ++t) best_vec[t] = B[row][t];
                    }
                    // Fast exact check on f2 (deg 3) then f1, g1, g2, D
                    if (eval_homog_zero_exact(polys[1], B[row]) &&
                        eval_homog_zero_exact(polys[0], B[row]) &&
                        eval_homog_zero_exact(polys[2], B[row]) &&
                        eval_homog_zero_exact(polys[3], B[row]) &&
                        !eval_homog_zero_exact(Dpoly, B[row])) {
                        exact_hits++;
                        cout << "EXACT_W_HIT orbit=" << oi << " p=" << p << " swap=" << swap_id
                             << " vec=(";
                        for (int t = 0; t < 7; ++t) cout << B[row][t] << (t < 6 ? "," : ")\n");
                    }
                }
            }
        }
        double mink = pow((double)p, 16.0 / 7.0);
        cout << "ORBIT_P3 " << oi << " p=" << p << " lattices=" << (p * p)
             << " min_norm=" << min_norm << " minkowski=" << mink
             << " ratio=" << (min_norm / mink)
             << " best_vec=(";
        for (int t = 0; t < 7; ++t) cout << best_vec[t] << (t < 6 ? "," : ")\n");
    }
    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "SUMMARY total_lattices=" << total_lattices << " exact_hits=" << exact_hits << " sec=" << sec << "\n";
    return 0;
}
