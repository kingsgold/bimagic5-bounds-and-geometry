// Round 13 Track A - Task 1:
// W_80(R) Exact Real Existence / Obstruction Multi-Start LM Solver.
// Parameterizes Q(v_+, v_-) in O^-(1_5^perp, R) via orthonormal (v_+, v_-) in 1_5^perp
// and runs 20,000 multi-start Levenberg-Marquardt optimizations (10,000 each sign)
// on the 3 exact equations: S1(D1) = 0, S2(D0) = 4/5, S2(D1) = 4/5.
// Strictly single-threaded.
//
// Build: g++ -O3 -std=c++17 -march=native w80_real_audit.cpp -o w80_real_audit

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// Orthonormal basis of 1_5^perp in R^5 (4x5)
static const double HELMERT[4][5] = {
    { 1.0/sqrt(2.0), -1.0/sqrt(2.0), 0.0, 0.0, 0.0 },
    { 1.0/sqrt(6.0),  1.0/sqrt(6.0), -2.0/sqrt(6.0), 0.0, 0.0 },
    { 1.0/sqrt(12.0), 1.0/sqrt(12.0), 1.0/sqrt(12.0), -3.0/sqrt(12.0), 0.0 },
    { 1.0/sqrt(20.0), 1.0/sqrt(20.0), 1.0/sqrt(20.0),  1.0/sqrt(20.0), -4.0/sqrt(20.0) }
};

struct Vec5 {
    double v[5];
};

static inline double dot5(const Vec5& a, const Vec5& b) {
    double s = 0.0;
    for (int i = 0; i < 5; ++i) s += a.v[i] * b.v[i];
    return s;
}

static inline Vec5 normalize5(Vec5 a) {
    double n = sqrt(dot5(a, a));
    for (int i = 0; i < 5; ++i) a.v[i] /= n;
    return a;
}

static inline Vec5 helmert_to_r5(const double c[4]) {
    Vec5 r{};
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 5; ++i)
            r.v[i] += c[k] * HELMERT[k][i];
    return r;
}

// M[i][j] = det(1, a, b, e_j, e_i)
static void build_MP(const Vec5& a, const Vec5& b, double M[5][5]) {
    for (int i = 0; i < 5; ++i) M[i][i] = 0.0;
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
            double sgn = (inv % 2 == 0) ? 1.0 : -1.0;
            double det3 = (a.v[q]*b.v[r] - a.v[r]*b.v[q])
                        - (a.v[p]*b.v[r] - a.v[r]*b.v[p])
                        + (a.v[p]*b.v[q] - a.v[q]*b.v[p]);
            double val = sgn * det3;
            M[i][j] = val;
            M[j][i] = -val;
        }
    }
}

static void build_Q(const Vec5& vp, const Vec5& vm, int sign, double Q[5][5]) {
    double M[5][5];
    build_MP(vp, vm, M);
    double fw = (double)sign / sqrt(5.0);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            Q[i][j] = vp.v[i]*vp.v[j] - vm.v[i]*vm.v[j] + fw * M[i][j];
}

// Build orthonormal basis {vp, vm, e3, e4} of 1_5^perp
static void complete_basis(const Vec5& vp, const Vec5& vm, Vec5& e3, Vec5& e4) {
    // Pick 2 Helmert basis vectors with smallest overlap and Gram-Schmidt
    Vec5 cands[4];
    for (int k = 0; k < 4; ++k) {
        double c[4] = {0,0,0,0}; c[k] = 1.0;
        cands[k] = helmert_to_r5(c);
    }
    int best1 = -1; double min_p = 1e9;
    for (int k = 0; k < 4; ++k) {
        Vec5 w = cands[k];
        double d1 = dot5(w, vp), d2 = dot5(w, vm);
        double rem = 1.0 - d1*d1 - d2*d2;
        if (rem > 0.1 && d1*d1 + d2*d2 < min_p) { min_p = d1*d1 + d2*d2; best1 = k; }
    }
    e3 = cands[best1];
    double d1 = dot5(e3, vp), d2 = dot5(e3, vm);
    for (int i = 0; i < 5; ++i) e3.v[i] -= d1*vp.v[i] + d2*vm.v[i];
    e3 = normalize5(e3);

    int best2 = -1; double max_rem = -1.0;
    for (int k = 0; k < 4; ++k) {
        Vec5 w = cands[k];
        double a1 = dot5(w, vp), a2 = dot5(w, vm), a3 = dot5(w, e3);
        double rem = 1.0 - a1*a1 - a2*a2 - a3*a3;
        if (rem > max_rem) { max_rem = rem; best2 = k; }
    }
    e4 = cands[best2];
    double a1 = dot5(e4, vp), a2 = dot5(e4, vm), a3 = dot5(e4, e3);
    for (int i = 0; i < 5; ++i) e4.v[i] -= a1*vp.v[i] + a2*vm.v[i] + a3*e3.v[i];
    e4 = normalize5(e4);
}

static void eval_res_and_jac(const Vec5& vp, const Vec5& vm, int sign, double res[3], double J[3][5]) {
    double Q[5][5];
    build_Q(vp, vm, sign, Q);
    res[0] = 0.0;
    res[1] = -0.8;
    res[2] = -0.8;
    for (int i = 0; i < 5; ++i) {
        res[0] += Q[i][4 - i];
        res[1] += Q[i][i] * Q[i][i];
        res[2] += Q[i][4 - i] * Q[i][4 - i];
    }

    Vec5 e3, e4;
    complete_basis(vp, vm, e3, e4);
    // 5 tangent directions:
    // 0: dvp = vm,  dvm = -vp
    // 1: dvp = e3,  dvm = 0
    // 2: dvp = e4,  dvm = 0
    // 3: dvp = 0,   dvm = e3
    // 4: dvp = 0,   dvm = e4
    Vec5 dvp[5] = {vm, e3, e4, {}, {}};
    Vec5 dvm[5] = {{}, {}, {}, e3, e4};
    for (int i = 0; i < 5; ++i) dvm[0].v[i] = -vp.v[i];

    double fw = (double)sign / sqrt(5.0);
    for (int col = 0; col < 5; ++col) {
        double M1[5][5], M2[5][5];
        build_MP(dvp[col], vm, M1);
        build_MP(vp, dvm[col], M2);
        double dQ[5][5];
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                dQ[i][j] = (dvp[col].v[i]*vp.v[j] + vp.v[i]*dvp[col].v[j])
                         - (dvm[col].v[i]*vm.v[j] + vm.v[i]*dvm[col].v[j])
                         + fw * (M1[i][j] + M2[i][j]);
            }
        }
        double j0 = 0.0, j1 = 0.0, j2 = 0.0;
        for (int i = 0; i < 5; ++i) {
            j0 += dQ[i][4 - i];
            j1 += 2.0 * Q[i][i] * dQ[i][i];
            j2 += 2.0 * Q[i][4 - i] * dQ[i][4 - i];
        }
        J[0][col] = j0;
        J[1][col] = j1;
        J[2][col] = j2;
    }
}

static bool solve5x5(double A[5][5], double b[5], double x[5]) {
    for (int c = 0; c < 5; ++c) {
        int piv = c;
        for (int r = c + 1; r < 5; ++r)
            if (fabs(A[r][c]) > fabs(A[piv][c])) piv = r;
        if (fabs(A[piv][c]) < 1e-30) return false;
        if (piv != c) {
            for (int j = c; j < 5; ++j) swap(A[c][j], A[piv][j]);
            swap(b[c], b[piv]);
        }
        double inv = 1.0 / A[c][c];
        for (int r = c + 1; r < 5; ++r) {
            double f = A[r][c] * inv;
            for (int j = c; j < 5; ++j) A[r][j] -= f * A[c][j];
            b[r] -= f * b[c];
        }
    }
    for (int r = 4; r >= 0; --r) {
        double s = b[r];
        for (int j = r + 1; j < 5; ++j) s -= A[r][j] * x[j];
        x[r] = s / A[r][r];
    }
    return true;
}

static double min_entry_gap(const double Q[5][5]) {
    double flat[25];
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            flat[i*5 + j] = Q[i][j];
    sort(flat, flat + 25);
    double mg = 1e9;
    for (int k = 1; k < 25; ++k) mg = min(mg, flat[k] - flat[k-1]);
    return mg;
}

static int dist_tol(const double Q[5][5], double tol = 1e-6) {
    double flat[25];
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            flat[i*5 + j] = Q[i][j];
    sort(flat, flat + 25);
    int d = 1;
    for (int k = 1; k < 25; ++k) if (flat[k] - flat[k-1] > tol) ++d;
    return d;
}

// Compute 3x3 J*J^T singular value check (smallest eigenvalue of J*J^T)
static double min_sv3(const double J[3][5]) {
    double G[3][3] = {};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 5; ++k)
                G[i][j] += J[i][k] * J[j][k];
    // Jacobi eigenvalues on 3x3 symmetric
    for (int it = 0; it < 25; ++it) {
        int p = 0, q = 1;
        double mx = fabs(G[0][1]);
        if (fabs(G[0][2]) > mx) { mx = fabs(G[0][2]); p = 0; q = 2; }
        if (fabs(G[1][2]) > mx) { mx = fabs(G[1][2]); p = 1; q = 2; }
        if (mx < 1e-24) break;
        double tau = (G[q][q] - G[p][p]) / (2.0 * G[p][q]);
        double t = (tau >= 0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau*tau));
        double c = 1.0 / sqrt(1.0 + t*t), s = t * c;
        double app = G[p][p], aqq = G[q][q], apq = G[p][q];
        G[p][p] = app - t * apq;
        G[q][q] = aqq + t * apq;
        G[p][q] = G[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r == p || r == q) continue;
            double grp = G[r][p], grq = G[r][q];
            G[r][p] = G[p][r] = c * grp - s * grq;
            G[r][q] = G[q][r] = s * grp + c * grq;
        }
    }
    double m = min({G[0][0], G[1][1], G[2][2]});
    return m > 0 ? sqrt(m) : 0.0;
}

struct Candidate {
    Vec5 vp, vm;
    int sign;
    double res_norm;
    double min_gap;
    double min_sv;
    double Q[5][5];
};

int main(int argc, char** argv) {
    int n_trials_per_sign = 10000;
    string out_path = "r13/track_a/w80_real_starts.json";
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        if (a == "--trials-per-sign" && i + 1 < argc) n_trials_per_sign = stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = chrono::steady_clock::now();
    mt19937_64 rng(20261213ULL);
    normal_distribution<double> ndist(0.0, 1.0);

    int total_starts = 0;
    int converged = 0;
    int d25_converged = 0;
    int d15_or_less = 0;
    int other_dist = 0;
    int smooth_d25 = 0;
    double best_res_overall = 1e9;
    double best_gap_d25 = 0.0;
    double min_sv_among_d25 = 1e9;

    vector<Candidate> saved;

    for (int sign : {1, -1}) {
        for (int tr = 0; tr < n_trials_per_sign; ++tr) {
            total_starts++;
            double c1[4], c2[4];
            for (int k = 0; k < 4; ++k) { c1[k] = ndist(rng); c2[k] = ndist(rng); }
            Vec5 vp = normalize5(helmert_to_r5(c1));
            Vec5 v2 = helmert_to_r5(c2);
            double d12 = dot5(v2, vp);
            for (int i = 0; i < 5; ++i) v2.v[i] -= d12 * vp.v[i];
            Vec5 vm = normalize5(v2);

            double lam = 1e-4;
            double res[3], J[3][5];
            eval_res_and_jac(vp, vm, sign, res, J);
            double nr2 = res[0]*res[0] + res[1]*res[1] + res[2]*res[2];

            for (int it = 0; it < 120; ++it) {
                if (nr2 < 1e-26) break;
                double A[5][5] = {}, b[5] = {};
                for (int r = 0; r < 5; ++r) {
                    for (int c = 0; c < 5; ++c) {
                        double s = 0.0;
                        for (int k = 0; k < 3; ++k) s += J[k][r] * J[k][c];
                        A[r][c] = s;
                    }
                    A[r][r] += lam;
                    double sb = 0.0;
                    for (int k = 0; k < 3; ++k) sb -= J[k][r] * res[k];
                    b[r] = sb;
                }
                double th[5] = {};
                if (!solve5x5(A, b, th)) { lam *= 10.0; continue; }
                double step_n = 0.0;
                for (int k = 0; k < 5; ++k) step_n += th[k]*th[k];
                if (step_n > 1.0) {
                    double sc = 1.0 / sqrt(step_n);
                    for (int k = 0; k < 5; ++k) th[k] *= sc;
                }

                Vec5 e3, e4;
                complete_basis(vp, vm, e3, e4);
                Vec5 vp_new, vm_new;
                for (int i = 0; i < 5; ++i) {
                    vp_new.v[i] = vp.v[i] + th[0]*vm.v[i] + th[1]*e3.v[i] + th[2]*e4.v[i];
                    vm_new.v[i] = vm.v[i] - th[0]*vp.v[i] + th[3]*e3.v[i] + th[4]*e4.v[i];
                }
                vp_new = normalize5(vp_new);
                double dd = dot5(vm_new, vp_new);
                for (int i = 0; i < 5; ++i) vm_new.v[i] -= dd * vp_new.v[i];
                vm_new = normalize5(vm_new);

                double res_new[3], J_new[3][5];
                eval_res_and_jac(vp_new, vm_new, sign, res_new, J_new);
                double nr2_new = res_new[0]*res_new[0] + res_new[1]*res_new[1] + res_new[2]*res_new[2];
                if (nr2_new < nr2) {
                    vp = vp_new; vm = vm_new;
                    for (int k = 0; k < 3; ++k) {
                        res[k] = res_new[k];
                        for (int c = 0; c < 5; ++c) J[k][c] = J_new[k][c];
                    }
                    nr2 = nr2_new;
                    lam = max(1e-13, lam * 0.3);
                } else {
                    lam = min(1e6, lam * 5.0);
                }
            }

            double nr = sqrt(nr2);
            best_res_overall = min(best_res_overall, nr);
            if (nr < 1e-12) {
                converged++;
                double Q[5][5];
                build_Q(vp, vm, sign, Q);
                int dt = dist_tol(Q, 1e-5);
                if (dt == 25) {
                    d25_converged++;
                    double mg = min_entry_gap(Q);
                    double msv = min_sv3(J);
                    if (msv > 1e-4) smooth_d25++;
                    min_sv_among_d25 = min(min_sv_among_d25, msv);
                    if (mg > best_gap_d25) best_gap_d25 = mg;

                    // Save well-separated distinct candidates (keep up to 25)
                    if (saved.size() < 25) {
                        bool far = true;
                        for (const auto& s : saved) {
                            double dQ = 0.0;
                            for (int i = 0; i < 5; ++i)
                                for (int j = 0; j < 5; ++j)
                                    dQ += (Q[i][j] - s.Q[i][j]) * (Q[i][j] - s.Q[i][j]);
                            if (dQ < 0.2) { far = false; break; }
                        }
                        if (far) {
                            Candidate cand;
                            cand.vp = vp; cand.vm = vm; cand.sign = sign;
                            cand.res_norm = nr; cand.min_gap = mg; cand.min_sv = msv;
                            for (int i = 0; i < 5; ++i)
                                for (int j = 0; j < 5; ++j)
                                    cand.Q[i][j] = Q[i][j];
                            saved.push_back(cand);
                        }
                    }
                } else if (dt <= 15) {
                    d15_or_less++;
                } else {
                    other_dist++;
                }
            }
        }
    }

    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

    ofstream ofs(out_path);
    ofs << setprecision(17);
    ofs << "{\n";
    ofs << "  \"trials_per_sign\": " << n_trials_per_sign << ",\n";
    ofs << "  \"total_starts\": " << total_starts << ",\n";
    ofs << "  \"converged_1e_12\": " << converged << ",\n";
    ofs << "  \"d25_converged\": " << d25_converged << ",\n";
    ofs << "  \"smooth_d25_sv_gt_1e_4\": " << smooth_d25 << ",\n";
    ofs << "  \"d15_or_less_converged\": " << d15_or_less << ",\n";
    ofs << "  \"other_dist_converged\": " << other_dist << ",\n";
    ofs << "  \"best_res_overall\": " << best_res_overall << ",\n";
    ofs << "  \"best_min_entry_gap_d25\": " << best_gap_d25 << ",\n";
    ofs << "  \"min_sv_among_d25\": " << (d25_converged ? min_sv_among_d25 : 0.0) << ",\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"candidates\": [\n";
    for (size_t idx = 0; idx < saved.size(); ++idx) {
        const auto& c = saved[idx];
        ofs << "    {\n";
        ofs << "      \"sign\": " << c.sign << ",\n";
        ofs << "      \"res_norm\": " << c.res_norm << ",\n";
        ofs << "      \"min_gap\": " << c.min_gap << ",\n";
        ofs << "      \"min_sv\": " << c.min_sv << ",\n";
        ofs << "      \"vp\": [" << c.vp.v[0] << ", " << c.vp.v[1] << ", " << c.vp.v[2] << ", " << c.vp.v[3] << ", " << c.vp.v[4] << "],\n";
        ofs << "      \"vm\": [" << c.vm.v[0] << ", " << c.vm.v[1] << ", " << c.vm.v[2] << ", " << c.vm.v[3] << ", " << c.vm.v[4] << "]\n";
        ofs << "    }" << (idx + 1 < saved.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    cout << "W80 real LM: total=" << total_starts
         << " converged=" << converged
         << " d25=" << d25_converged
         << " smooth_d25=" << smooth_d25
         << " d<=15=" << d15_or_less
         << " other=" << other_dist
         << " best_gap=" << best_gap_d25
         << " saved=" << saved.size()
         << " elapsed=" << elapsed << "s\n";
    return 0;
}
