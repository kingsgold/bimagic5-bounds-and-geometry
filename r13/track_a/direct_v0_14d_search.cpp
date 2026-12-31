// Round 13 Track A - Task 3:
// Free-S2 Direct Z^14 Integer Tabu / Simulated Annealing Solver.
// Operates directly on u in Z^14 (all 12 S1 = 0 automatically, ZERO fixed-S2 constraint).
// Minimizes exact quadratic defect sum_{k=1..10} |f_k(u)| with entry-collision and U_pi repulsion.
// Supports both random seeds and rounded smooth dist=25 V_nondeg(R) / W_80(R) seeds across R in [300, 50000].
// Strictly single-threaded.
//
// Build: g++ -O3 -std=c++17 -march=native direct_v0_14d_search.cpp -o direct_v0_14d_search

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
#include <random>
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
    while (x > 0) { s.push_back(char('0' + (int)(x % 10))); x /= 10; }
    if (neg) s.push_back('-');
    reverse(s.begin(), s.end());
    return s;
}

struct ProblemData {
    int B14[14][25];
    int LINES[12][5];
    int S5[120][5];
    int chosen[10] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11};
    vector<pair<int, int>> b_nz[14]; // (cell_k, val)
    vector<int> cell_lines[25];      // which lines contain cell k
    vector<int> basis_lines[14];     // which lines are affected by u[a]
};

static ProblemData load_problem(istream& in) {
    ProblemData pd;
    for (int a = 0; a < 14; ++a)
        for (int k = 0; k < 25; ++k)
            in >> pd.B14[a][k];
    for (int m = 0; m < 12; ++m)
        for (int t = 0; t < 5; ++t)
            in >> pd.LINES[m][t];

    // Verify all 12 S1 sums vanish for all 14 basis vectors
    for (int a = 0; a < 14; ++a) {
        for (int m = 0; m < 12; ++m) {
            int s = 0;
            for (int t = 0; t < 5; ++t) s += pd.B14[a][pd.LINES[m][t]];
            assert(s == 0);
        }
        for (int k = 0; k < 25; ++k)
            if (pd.B14[a][k] != 0) pd.b_nz[a].push_back({k, pd.B14[a][k]});
    }
    for (int m = 0; m < 12; ++m)
        for (int t = 0; t < 5; ++t)
            pd.cell_lines[pd.LINES[m][t]].push_back(m);
    for (int a = 0; a < 14; ++a) {
        bool seen[12] = {};
        for (auto [k, v] : pd.b_nz[a])
            for (int m : pd.cell_lines[k]) seen[m] = true;
        for (int m = 0; m < 12; ++m) if (seen[m]) pd.basis_lines[a].push_back(m);
    }

    int p[5] = {0, 1, 2, 3, 4};
    int idx = 0;
    do {
        for (int i = 0; i < 5; ++i) pd.S5[idx][i] = p[i];
        idx++;
    } while (next_permutation(p, p + 5));
    assert(idx == 120);
    return pd;
}

struct State {
    i64 u[14];
    i64 X[25];
    i128 s2[12];
    i128 quad_def;   // sum_{k=1..10} |s2[chosen[k]] - s2[0]|
    i128 min_line_def; // min over ref_line of sum_{m=0..11} |s2[m] - s2[ref]|
    int dist;
    int s2_matches;
    int max_upi_pairs;
    i128 mode_s2;
};

static int count_distinct(const i64 X[25]) {
    i64 tmp[25];
    for (int i = 0; i < 25; ++i) tmp[i] = X[i];
    sort(tmp, tmp + 25);
    int d = 1;
    for (int i = 1; i < 25; ++i) if (tmp[i] != tmp[i - 1]) ++d;
    return d;
}

// Fast check of max U_pi pair agreement (out of 10 pairs) when dist < 25 or periodically
static int max_upi_agreement(const i64 X[25], const ProblemData& pd) {
    int best = 0;
    for (int px = 0; px < 120; ++px) {
        const int* pi = pd.S5[px];
        int cnt = 0;
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (X[pi[i] * 5 + j] == X[pi[j] * 5 + i]) ++cnt;
        if (cnt > best) best = cnt;
    }
    return best;
}

static void eval_full(const ProblemData& pd, State& st) {
    for (int k = 0; k < 25; ++k) {
        i64 v = 0;
        for (int a = 0; a < 14; ++a) v += st.u[a] * pd.B14[a][k];
        st.X[k] = v;
    }
    for (int m = 0; m < 12; ++m) {
        i128 s = 0;
        for (int t = 0; t < 5; ++t) {
            i128 x = st.X[pd.LINES[m][t]];
            s += x * x;
        }
        st.s2[m] = s;
    }
    st.quad_def = 0;
    for (int k = 0; k < 10; ++k) {
        i128 d = st.s2[pd.chosen[k]] - st.s2[0];
        st.quad_def += (d < 0 ? -d : d);
    }
    // Mode of s2[0..11]
    int best_f = 0;
    i128 best_v = st.s2[0];
    for (int i = 0; i < 12; ++i) {
        int f = 0;
        for (int j = 0; j < 12; ++j) if (st.s2[j] == st.s2[i]) ++f;
        if (f > best_f) { best_f = f; best_v = st.s2[i]; }
    }
    st.s2_matches = best_f;
    st.mode_s2 = best_v;
    st.min_line_def = 0;
    for (int i = 0; i < 12; ++i) {
        i128 d = st.s2[i] - best_v;
        st.min_line_def += (d < 0 ? -d : d);
    }
    st.dist = count_distinct(st.X);
    st.max_upi_pairs = (st.dist == 25) ? 0 : max_upi_agreement(st.X, pd);
}

// Fast incremental evaluation of changing u[a] += delta
static inline i128 eval_delta_cost(
    const ProblemData& pd, const State& st, int a, i64 delta,
    double w_coll, double w_upi, double& out_rel_def, int& out_dist, int& out_s2m
) {
    i64 Xnew[25];
    for (int k = 0; k < 25; ++k) Xnew[k] = st.X[k];
    for (auto [k, bv] : pd.b_nz[a]) Xnew[k] += delta * bv;

    i128 s2new[12];
    for (int m = 0; m < 12; ++m) s2new[m] = st.s2[m];
    for (int m : pd.basis_lines[a]) {
        i128 s = 0;
        for (int t = 0; t < 5; ++t) {
            i128 x = Xnew[pd.LINES[m][t]];
            s += x * x;
        }
        s2new[m] = s;
    }

    i128 qd = 0;
    for (int k = 0; k < 10; ++k) {
        i128 d = s2new[pd.chosen[k]] - s2new[0];
        qd += (d < 0 ? -d : d);
    }

    int d_cnt = count_distinct(Xnew);
    int best_f = 1;
    i128 mode_v = s2new[0];
    for (int i = 0; i < 12; ++i) {
        int f = 1;
        for (int j = i + 1; j < 12; ++j) if (s2new[j] == s2new[i]) ++f;
        if (f > best_f) { best_f = f; mode_v = s2new[i]; }
    }
    i128 mld = 0;
    double sqrt_pen = 0.0;
    for (int m = 0; m < 12; ++m) {
        i128 d = s2new[m] - mode_v;
        i128 ad = (d < 0 ? -d : d);
        mld += ad;
        sqrt_pen += sqrt((double)ad);
    }

    out_dist = d_cnt;
    out_s2m = best_f;
    double denom = (double)mode_v;
    if (denom < 1.0) denom = 1.0;
    out_rel_def = (double)qd / (10.0 * denom);

    // Scale-invariant objective: relative quadratic defect + concave sqrt-defect + strong match bonus
    double pen = ((double)mld + 0.1 * (double)qd) / denom + 0.25 * sqrt_pen / sqrt(denom);
    if (d_cnt < 25) pen += w_coll * (25 - d_cnt);
    if (d_cnt <= 15) pen += w_upi;
    return (i128)(pen * 1e6);
}

// Damped Newton step in double precision on F10(u) = 0 to snap back to V_nondeg(R)
static bool newton_snap_integer(const ProblemData& pd, const i64 u_in[14], i64 u_out[14], int n_iters = 5) {
    double u[14];
    double norm2 = 0.0;
    for (int a = 0; a < 14; ++a) { u[a] = (double)u_in[a]; norm2 += u[a] * u[a]; }
    if (norm2 < 10.0) return false;
    double scale = sqrt(norm2);
    for (int a = 0; a < 14; ++a) u[a] /= scale;

    for (int it = 0; it < n_iters; ++it) {
        double X[25] = {};
        for (int k = 0; k < 25; ++k)
            for (int a = 0; a < 14; ++a)
                X[k] += u[a] * pd.B14[a][k];
        double s[12] = {};
        for (int m = 0; m < 12; ++m)
            for (int t = 0; t < 5; ++t)
                s[m] += X[pd.LINES[m][t]] * X[pd.LINES[m][t]];

        double F[10], J[10][14];
        for (int qi = 0; qi < 10; ++qi) {
            int li = pd.chosen[qi];
            F[qi] = s[li] - s[0];
            for (int a = 0; a < 14; ++a) {
                double d1 = 0.0, d0 = 0.0;
                for (int t = 0; t < 5; ++t) {
                    d1 += X[pd.LINES[li][t]] * pd.B14[a][pd.LINES[li][t]];
                    d0 += X[pd.LINES[0][t]] * pd.B14[a][pd.LINES[0][t]];
                }
                J[qi][a] = 2.0 * (d1 - d0);
            }
        }
        // Solve normal equations (J^T J + 1e-8 I) du = -J^T F (minimum norm step)
        double A[14][14] = {}, b[14] = {};
        for (int r = 0; r < 14; ++r) {
            for (int c = 0; c < 14; ++c) {
                double sum = 0.0;
                for (int qi = 0; qi < 10; ++qi) sum += J[qi][r] * J[qi][c];
                A[r][c] = sum;
            }
            A[r][r] += 1e-6;
            double sb = 0.0;
            for (int qi = 0; qi < 10; ++qi) sb -= J[qi][r] * F[qi];
            b[r] = sb;
        }
        for (int c = 0; c < 14; ++c) {
            int piv = c;
            for (int r = c + 1; r < 14; ++r) if (fabs(A[r][c]) > fabs(A[piv][c])) piv = r;
            if (fabs(A[piv][c]) < 1e-18) return false;
            if (piv != c) { for (int j = c; j < 14; ++j) swap(A[c][j], A[piv][j]); swap(b[c], b[piv]); }
            double inv = 1.0 / A[c][c];
            for (int r = c + 1; r < 14; ++r) {
                double f = A[r][c] * inv;
                for (int j = c; j < 14; ++j) A[r][j] -= f * A[c][j];
                b[r] -= f * b[c];
            }
        }
        double du[14] = {};
        for (int r = 13; r >= 0; --r) {
            double sm = b[r];
            for (int j = r + 1; j < 14; ++j) sm -= A[r][j] * du[j];
            du[r] = sm / A[r][r];
        }
        for (int a = 0; a < 14; ++a) u[a] += du[a];
        double nn = 0.0;
        for (int a = 0; a < 14; ++a) nn += u[a] * u[a];
        nn = sqrt(nn);
        if (nn < 1e-12) return false;
        for (int a = 0; a < 14; ++a) u[a] /= nn;
    }
    for (int a = 0; a < 14; ++a) u_out[a] = llround(u[a] * scale);
    return true;
}

struct BestHit {
    int score = 0;
    int dist = 0;
    i128 quad_def = 0;
    i128 min_line_def = 0;
    i128 mode_s2 = 0;
    double rel_def = 1e9;
    string seed_type;
    i64 scale_R = 0;
    i64 u[14] = {};
    i64 X[25] = {};
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string in_path = "r13/track_a/direct_14d_seeds.in";
    string out_json = "r13/track_a/direct_14d_search.json";
    double time_budget_sec = 130.0;
    int random_starts = 60;
    uint64_t rng_seed = 20261213ULL;

    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--budget" && i + 1 < argc) time_budget_sec = stod(argv[++i]);
        else if (a == "--rand-starts" && i + 1 < argc) random_starts = stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) rng_seed = stoull(argv[++i]);
    }

    ifstream ifs(in_path);
    assert(ifs.good());
    ProblemData pd = load_problem(ifs);

    int n_real_seeds = 0;
    ifs >> n_real_seeds;
    vector<array<double, 14>> real_seeds(n_real_seeds);
    for (int i = 0; i < n_real_seeds; ++i)
        for (int a = 0; a < 14; ++a)
            ifs >> real_seeds[i][a];

    vector<i64> scales = {300, 450, 750, 1200, 2500, 5000, 10000, 20000, 35000, 50000};
    mt19937_64 rng(rng_seed);
    auto t0 = chrono::steady_clock::now();

    i64 total_evals = 0;
    int total_starts = 0;
    int best_score_d25 = 0;
    BestHit best_d25_score_hit;
    BestHit best_d25_rel_hit;
    best_d25_rel_hit.rel_def = 1e9;
    vector<BestHit> notable_hits; // score >= 21 with dist == 25 (up to 30)
    int score_hist_d25[25] = {};

    auto record_state = [&](const State& st, const string& stype, i64 R) {
        if (st.dist != 25) return;
        int sc = 12 + st.s2_matches;
        if (sc >= 0 && sc <= 24) score_hist_d25[sc]++;
        double denom = max(1.0, (double)st.mode_s2);
        double rel = (double)st.quad_def / (10.0 * denom);

        bool better_sc = (sc > best_score_d25) || (sc == best_score_d25 && st.quad_def < best_d25_score_hit.quad_def);
        if (better_sc) {
            best_score_d25 = sc;
            best_d25_score_hit.score = sc;
            best_d25_score_hit.dist = st.dist;
            best_d25_score_hit.quad_def = st.quad_def;
            best_d25_score_hit.min_line_def = st.min_line_def;
            best_d25_score_hit.mode_s2 = st.mode_s2;
            best_d25_score_hit.rel_def = rel;
            best_d25_score_hit.seed_type = stype;
            best_d25_score_hit.scale_R = R;
            for (int a = 0; a < 14; ++a) best_d25_score_hit.u[a] = st.u[a];
            for (int k = 0; k < 25; ++k) best_d25_score_hit.X[k] = st.X[k];
        }
        if (rel < best_d25_rel_hit.rel_def) {
            best_d25_rel_hit.score = sc;
            best_d25_rel_hit.dist = st.dist;
            best_d25_rel_hit.quad_def = st.quad_def;
            best_d25_rel_hit.min_line_def = st.min_line_def;
            best_d25_rel_hit.mode_s2 = st.mode_s2;
            best_d25_rel_hit.rel_def = rel;
            best_d25_rel_hit.seed_type = stype;
            best_d25_rel_hit.scale_R = R;
            for (int a = 0; a < 14; ++a) best_d25_rel_hit.u[a] = st.u[a];
            for (int k = 0; k < 25; ++k) best_d25_rel_hit.X[k] = st.X[k];
        }
        if (sc >= 21 && notable_hits.size() < 40) {
            bool dup = false;
            for (const auto& h : notable_hits) {
                bool eq = true;
                for (int a = 0; a < 14; ++a) if (h.u[a] != st.u[a]) { eq = false; break; }
                if (eq) { dup = true; break; }
            }
            if (!dup) {
                BestHit bh;
                bh.score = sc; bh.dist = st.dist; bh.quad_def = st.quad_def;
                bh.min_line_def = st.min_line_def; bh.mode_s2 = st.mode_s2;
                bh.rel_def = rel; bh.seed_type = stype; bh.scale_R = R;
                for (int a = 0; a < 14; ++a) bh.u[a] = st.u[a];
                for (int k = 0; k < 25; ++k) bh.X[k] = st.X[k];
                notable_hits.push_back(bh);
            }
        }
    };

    auto run_tabu_sa = [&](State& st, const string& stype, i64 R, int max_steps) {
        eval_full(pd, st);
        record_state(st, stype, R);

        int tabu_until[14][2] = {}; // tabu for (coord, dir)
        double w_coll = 0.5;
        double w_upi = 1.0;

        // Multi-scale step schedule
        vector<i64> step_pool = {1, 2, 3, 5, 10};
        if (R >= 3000) { step_pool.push_back(25); step_pool.push_back(60); }
        if (R >= 15000) { step_pool.push_back(150); }

        double temp = 0.005;
        for (int step = 1; step <= max_steps; ++step) {
            if ((step & 255) == 0) {
                double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (el > time_budget_sec) break;
                temp *= 0.96;
            }

            // Periodic Newton integer snap toward V_nondeg(R)
            if (step % 400 == 0) {
                i64 u_snap[14];
                if (newton_snap_integer(pd, st.u, u_snap, 4)) {
                    State cand;
                    for (int a = 0; a < 14; ++a) cand.u[a] = u_snap[a];
                    eval_full(pd, cand);
                    total_evals++;
                    record_state(cand, stype, R);
                    if (cand.dist == 25 && cand.quad_def <= st.quad_def * 2) {
                        st = cand;
                    }
                }
            }

            // Evaluate best / SA-sampled single-coordinate move across 14 coords x {+, -} with current step size
            i64 delta_mag = 1;
            if (step < max_steps / 2) {
                delta_mag = step_pool[rng() % step_pool.size()];
            } else if (step < (3 * max_steps) / 4) {
                delta_mag = (rng() % 3 == 0) ? 2 : 1;
            }

            int best_a = -1, best_dir = 0;
            i64 best_delta = 0;
            i128 best_cost = (i128)1 << 120;
            int best_dist = 0, best_s2m = 0;

            // Sample all 28 single-coord moves (delta_mag) or random subset + 1
            for (int a = 0; a < 14; ++a) {
                for (int dir : {0, 1}) {
                    i64 d = (dir == 0) ? delta_mag : -delta_mag;
                    total_evals++;
                    double rdef = 0.0;
                    int dc = 0, s2m = 0;
                    i128 cost = eval_delta_cost(pd, st, a, d, w_coll, w_upi, rdef, dc, s2m);
                    cost -= (i128)(s2m * 0.12 * 1e6);
                    bool is_tabu = (step < tabu_until[a][dir]);
                    bool aspiration = (dc == 25 && s2m > st.s2_matches);
                    if (!is_tabu || aspiration) {
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_a = a; best_dir = dir; best_delta = d;
                            best_dist = dc; best_s2m = s2m;
                        }
                    }
                }
            }

            if (best_a < 0) continue;

            // Current penalized cost matching eval_delta_cost (scaled by 1e6)
            double cur_denom = (double)max((i128)1, st.mode_s2);
            double cur_sqrt_pen = 0.0;
            for (int m = 0; m < 12; ++m) {
                i128 d = st.s2[m] - st.mode_s2;
                cur_sqrt_pen += sqrt((double)(d < 0 ? -d : d));
            }
            double cur_pen = (((double)st.min_line_def + 0.1 * (double)st.quad_def) / cur_denom + 0.25 * cur_sqrt_pen / sqrt(cur_denom));
            if (st.dist < 25) cur_pen += w_coll * (25 - st.dist);
            if (st.dist <= 15) cur_pen += w_upi;
            cur_pen -= st.s2_matches * 0.12;
            cur_pen *= 1e6;

            bool accept = ((double)best_cost <= cur_pen);
            if (!accept && temp > 1e-6) {
                double diff = (((double)best_cost - cur_pen) / 1e6) / temp;
                if (diff < 30.0) {
                    double prob = exp(-diff);
                    if (uniform_real_distribution<double>(0.0, 1.0)(rng) < prob) accept = true;
                }
            }

            if (accept) {
                st.u[best_a] += best_delta;
                eval_full(pd, st);
                tabu_until[best_a][1 - best_dir] = step + 7 + (int)(rng() % 5);
                record_state(st, stype, R);
                if (st.quad_def == 0 && st.dist == 25) {
                    // EXACT 24/24 SOLUTION!
                    break;
                }
            } else {
                // Random perturbation move of step 1 on a random coord to escape local trap
                int ra = (int)(rng() % 14);
                int rdir = (int)(rng() % 2);
                st.u[ra] += (rdir == 0 ? 1 : -1);
                eval_full(pd, st);
                tabu_until[ra][1 - rdir] = step + 5;
                record_state(st, stype, R);
            }
        }

        // Final greedy pair-coordinate polish around best local state if close
        if (st.dist == 25) {
            for (int pass = 0; pass < 3; ++pass) {
                bool improved = false;
                for (int a = 0; a < 14; ++a) {
                    for (int b = a + 1; b < 14; ++b) {
                        for (int da : {-1, 1}) {
                            for (int db : {-1, 1}) {
                                st.u[a] += da; st.u[b] += db;
                                State cand = st;
                                eval_full(pd, cand);
                                total_evals++;
                                record_state(cand, stype, R);
                                if (cand.dist == 25 &&
                                    (cand.s2_matches > st.s2_matches ||
                                     (cand.s2_matches == st.s2_matches && cand.quad_def < st.quad_def))) {
                                    st = cand;
                                    improved = true;
                                } else {
                                    st.u[a] -= da; st.u[b] -= db;
                                }
                            }
                        }
                    }
                }
                if (!improved) break;
            }
        }
    };

    normal_distribution<double> ndist(0.0, 1.0);
    int real_idx = 0;
    int rand_done = 0;

    while (true) {
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (el >= time_budget_sec) break;

        // 1. Real smooth seed (exact first pass, small random jitter on subsequent passes)
        {
            int si = real_idx % n_real_seeds;
            int ri = (real_idx / n_real_seeds) % (int)scales.size();
            int pass = real_idx / (n_real_seeds * (int)scales.size());
            i64 R = scales[ri];
            real_idx++;
            State st{};
            for (int a = 0; a < 14; ++a) {
                i64 jitter = (pass == 0) ? 0 : ((i64)(rng() % 7) - 3);
                st.u[a] = llround(real_seeds[si][a] * (double)R) + jitter;
            }
            total_starts++;
            run_tabu_sa(st, "real_smooth_seed", R, 4500);
        }

        el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (el >= time_budget_sec) break;

        // 2. Random start (alternating Newton-snapped and pure random integer)
        {
            i64 R = scales[rand_done % (int)scales.size()];
            bool do_snap = (rand_done % 3 != 2);
            rand_done++;
            double v[14], n2 = 0.0;
            for (int a = 0; a < 14; ++a) { v[a] = ndist(rng); n2 += v[a] * v[a]; }
            double sc = (double)R / sqrt(n2);
            State st{};
            for (int a = 0; a < 14; ++a) st.u[a] = llround(v[a] * sc);
            if (do_snap) {
                i64 u_snap[14];
                if (newton_snap_integer(pd, st.u, u_snap, 10)) {
                    for (int a = 0; a < 14; ++a) st.u[a] = u_snap[a];
                }
            }
            total_starts++;
            run_tabu_sa(st, do_snap ? "random_snapped" : "random_raw", R, 4500);
        }
    }

    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

    auto hit_to_json = [&](const BestHit& h, int indent) {
        string pad(indent, ' ');
        ostringstream oss;
        oss << "{\n";
        oss << pad << "  \"score\": " << h.score << ",\n";
        oss << pad << "  \"dist\": " << h.dist << ",\n";
        oss << pad << "  \"quad_def\": \"" << i128_to_str(h.quad_def) << "\",\n";
        oss << pad << "  \"min_line_def\": \"" << i128_to_str(h.min_line_def) << "\",\n";
        oss << pad << "  \"mode_S2\": \"" << i128_to_str(h.mode_s2) << "\",\n";
        oss << pad << "  \"rel_def\": " << setprecision(10) << h.rel_def << ",\n";
        oss << pad << "  \"seed_type\": \"" << h.seed_type << "\",\n";
        oss << pad << "  \"scale_R\": " << h.scale_R << ",\n";
        oss << pad << "  \"u14\": [";
        for (int a = 0; a < 14; ++a) oss << h.u[a] << (a < 13 ? ", " : "");
        oss << "],\n";
        oss << pad << "  \"grid\": [";
        for (int r = 0; r < 5; ++r) {
            oss << "[";
            for (int c = 0; c < 5; ++c) oss << h.X[r * 5 + c] << (c < 4 ? ", " : "");
            oss << "]" << (r < 4 ? ", " : "");
        }
        oss << "]\n";
        oss << pad << "}";
        return oss.str();
    };

    ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"total_starts\": " << total_starts << ",\n";
    ofs << "  \"real_seed_starts\": " << real_idx << ",\n";
    ofs << "  \"random_snapped_starts\": " << rand_done << ",\n";
    ofs << "  \"total_evals\": " << total_evals << ",\n";
    ofs << "  \"elapsed_sec\": " << setprecision(6) << elapsed << ",\n";
    ofs << "  \"best_score_d25\": " << best_score_d25 << ",\n";
    ofs << "  \"score_hits_d25\": {\n";
    for (int sc = 13; sc <= 24; ++sc) {
        ofs << "    \"" << sc << "_of_24\": " << score_hist_d25[sc] << (sc < 24 ? "," : "") << "\n";
    }
    ofs << "  },\n";
    ofs << "  \"best_d25_by_score\": " << hit_to_json(best_d25_score_hit, 2) << ",\n";
    ofs << "  \"best_d25_by_rel_def\": " << hit_to_json(best_d25_rel_hit, 2) << ",\n";
    ofs << "  \"notable_d25_ge_21\": [\n";
    for (size_t i = 0; i < notable_hits.size(); ++i) {
        ofs << "    " << hit_to_json(notable_hits[i], 4) << (i + 1 < notable_hits.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    cout << "Direct 14D search done: starts=" << total_starts
         << " evals=" << total_evals
         << " best_score_d25=" << best_score_d25 << "/24"
         << " best_rel_def=" << best_d25_rel_hit.rel_def
         << " elapsed=" << elapsed << "s\n";
    return 0;
}
