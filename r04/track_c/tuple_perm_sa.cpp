// Round 4 Track C: Exact-Row-Tuple Permutation & Row-Trade Simulated Annealing
// Strictly single-threaded C++17 (-O3 -march=native).
// Hard 10/24 invariant at every step:
//   - 25 pairwise distinct entries in [-B, B] satisfying subset congruence
//   - All 5 rows have exact S1 = 0 and S2 = S2_target
// Inner moves (~5ns, O(1)): within-row column swap (r, c1) <-> (r, c2)
// Outer moves:
//   - Guided 1-row tuple replacement (by1 / pair_data Rem3 + exact 5-bit DP)
//   - Partial-row Rem3 replacement (keep 2 columns, replace 3 via pair_data)
//   - 2-row column-preserving exchange + guided re-complete & free 2-row ruin-recreate
//   - Exact 2-row finish check when 3 rows are fixed
// Every 20/24 hit (col_pen == 0) runs full 120-transversal (900 (2,2,1) + (4,1)) check.

#include "transversals.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

struct Tuple5 {
    int32_t v[5];
};

struct Rem3 {
    int16_t a, b, c;
};

struct SqTable {
    int64_t max_val = 0;
    uint64_t qr64_mask = 0;
    std::vector<uint64_t> bits;
    std::vector<int32_t> root_tbl;

    void init(int64_t m) {
        max_val = m;
        qr64_mask = 0;
        for (int r = 0; r < 64; ++r) qr64_mask |= (uint64_t(1) << ((r * r) & 63));
        bits.assign((m >> 6) + 2, 0);
        root_tbl.assign(m + 1, -1);
        for (int64_t r = 0; r * r <= m; ++r) {
            int64_t q = r * r;
            bits[q >> 6] |= (uint64_t(1) << (q & 63));
            root_tbl[q] = (int32_t)r;
        }
    }

    inline int32_t isqrt_pos(int64_t x) const {
        if (x <= 0 || x > max_val) return -1;
        if (!((qr64_mask >> (x & 63)) & 1ULL)) return -1;
        if (!((bits[x >> 6] >> (x & 63)) & 1ULL)) return -1;
        return root_tbl[x];
    }

    inline int32_t isqrt_nonneg(int64_t x) const {
        if (x == 0) return 0;
        return isqrt_pos(x);
    }
};

enum class SubsetType {
    ALL,
    MOD5_1,
    MOD5_2
};

static SubsetType parse_subset(const std::string& s) {
    if (s == "all") return SubsetType::ALL;
    if (s == "1mod5") return SubsetType::MOD5_1;
    if (s == "2mod5") return SubsetType::MOD5_2;
    std::cerr << "Unknown subset: " << s << "\n";
    std::exit(2);
}

static std::string subset_name(SubsetType st) {
    switch (st) {
        case SubsetType::ALL: return "all";
        case SubsetType::MOD5_1: return "1mod5";
        case SubsetType::MOD5_2: return "2mod5";
    }
    return "all";
}

static inline int pos_mod(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

static bool is_allowed_val(int x, SubsetType st) {
    switch (st) {
        case SubsetType::ALL: return true;
        case SubsetType::MOD5_1: return pos_mod(x, 5) == 1;
        case SubsetType::MOD5_2: return pos_mod(x, 5) == 2;
    }
    return true;
}

static inline int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

struct TupleDB {
    int64_t S2 = 0;
    int B = 0;
    int offset = 0;
    int range = 0;
    SubsetType subset = SubsetType::ALL;
    std::vector<uint8_t> allowed;
    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;

    inline bool in_box_allowed(int64_t x) const {
        return x >= -B && x <= B && allowed[(int)x + offset] != 0;
    }

    inline int64_t pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        return (int64_t)px * (2 * range - px - 1) / 2 + (py - px - 1);
    }

    inline uint32_t get_pair_cnt(int x, int y) const {
        if (x == y) return 0;
        int64_t pid = pair_id(x + offset, y + offset);
        return pair_off[pid + 1] - pair_off[pid];
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        if (x == y) { count = 0; return nullptr; }
        int64_t pid = pair_id(x + offset, y + offset);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        count = e - s;
        return pair_data.data() + s;
    }

    void build(int64_t s2, SubsetType st, const SqTable& sq, bool build_pairs = true) {
        S2 = s2;
        subset = st;
        double max_m2 = 0.8 * (double)(S2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        offset = B;
        range = 2 * B + 1;
        allowed.assign(range, 0);
        for (int x = -B; x <= B; ++x) {
            if (is_allowed_val(x, subset)) allowed[x + offset] = 1;
        }
        tuples.clear();

        int step_a = (subset == SubsetType::ALL) ? 1 : 5;
        int rem_mod = (subset == SubsetType::MOD5_1) ? 1 : ((subset == SubsetType::MOD5_2) ? 2 : 0);
        auto align_up = [&](int v) -> int {
            if (step_a == 1) return v;
            int r = pos_mod(v, 5);
            int diff = (rem_mod - r + 5) % 5;
            return v + diff;
        };

        for (int a0 = align_up(-B); a0 <= -2; a0 += step_a) {
            int a1_max = std::min(B - 3, floor_div(-a0 - 6, 4));
            int64_t q0 = (int64_t)a0 * a0;
            for (int a1 = align_up(a0 + 1); a1 <= a1_max; a1 += step_a) {
                int64_t q1 = q0 + (int64_t)a1 * a1;
                if (q1 >= S2) {
                    if (a1 >= 0) break;
                    continue;
                }
                int s2_sum = a0 + a1;
                int a2_min = std::max(a1 + 1, -(s2_sum + 2 * B - 1));
                int a2_max = std::min(B - 2, floor_div(-(s2_sum + 3), 3));
                for (int a2 = align_up(a2_min); a2 <= a2_max; a2 += step_a) {
                    int64_t s3 = (int64_t)s2_sum + a2;
                    int64_t q3 = q1 + (int64_t)a2 * a2;
                    if (q3 >= S2) {
                        if (a2 >= 0) break;
                        continue;
                    }
                    int64_t disc = 2 * (S2 - q3) - s3 * s3;
                    int32_t d = sq.isqrt_pos(disc);
                    if (d <= 0) continue;
                    if ((((-s3) - d) & 1) != 0) continue;
                    int64_t a3 = (-s3 - d) / 2;
                    int64_t a4 = (-s3 + d) / 2;
                    if (a3 <= a2 || a4 > B) continue;
                    if (!allowed[(int)a3 + offset] || !allowed[(int)a4 + offset]) continue;
                    tuples.push_back(Tuple5{{a0, a1, a2, (int32_t)a3, (int32_t)a4}});
                }
            }
        }

        if (!build_pairs) return;

        by1.assign(range, {});
        int64_t num_pairs = (int64_t)range * (range - 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);
        for (int tid = 0; tid < (int)tuples.size(); ++tid) {
            const auto& t = tuples[tid];
            for (int i = 0; i < 5; ++i) by1[t.v[i] + offset].push_back(tid);
            for (int i = 0; i < 5; ++i) {
                for (int j = i + 1; j < 5; ++j) {
                    counts[pair_id(t.v[i] + offset, t.v[j] + offset)]++;
                }
            }
        }

        pair_off.assign(num_pairs + 1, 0);
        for (int64_t i = 0; i < num_pairs; ++i) pair_off[i + 1] = pair_off[i] + counts[i];
        pair_data.resize(pair_off[num_pairs]);
        std::vector<uint32_t> write_pos = pair_off;

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                for (int j = i + 1; j < 5; ++j) {
                    int16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = (int16_t)t.v[k];
                    int64_t pid = pair_id(t.v[i] + offset, t.v[j] + offset);
                    pair_data[write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }
};

// Precomputed 5-bit DP mask lists grouped by popcount (0..4)
struct DP5Tables {
    std::vector<uint8_t> masks[5];
    DP5Tables() {
        for (int m = 0; m < 32; ++m) {
            int pc = __builtin_popcount(m);
            if (pc < 5) masks[pc].push_back((uint8_t)m);
        }
    }
};
static const DP5Tables g_dp5;

static inline int64_t solve_5bit_cost(const int64_t cost[5][5]) {
    int64_t dp[32];
    for (int i = 0; i < 32; ++i) dp[i] = (1LL << 60);
    dp[0] = 0;
    for (int c = 0; c < 5; ++c) {
        for (uint8_t m : g_dp5.masks[c]) {
            int64_t base = dp[m];
            if (base >= (1LL << 59)) continue;
            for (int i = 0; i < 5; ++i) {
                if (!(m & (1 << i))) {
                    int nm = m | (1 << i);
                    int64_t v = base + cost[i][c];
                    if (v < dp[nm]) dp[nm] = v;
                }
            }
        }
    }
    return dp[31];
}

static inline int64_t solve_5bit_perm(const int64_t cost[5][5], int perm_out[5]) {
    int64_t dp[32];
    uint8_t parent_i[32]{};
    for (int i = 0; i < 32; ++i) dp[i] = (1LL << 60);
    dp[0] = 0;
    for (int c = 0; c < 5; ++c) {
        for (uint8_t m : g_dp5.masks[c]) {
            int64_t base = dp[m];
            if (base >= (1LL << 59)) continue;
            for (int i = 0; i < 5; ++i) {
                if (!(m & (1 << i))) {
                    int nm = m | (1 << i);
                    int64_t v = base + cost[i][c];
                    if (v < dp[nm]) {
                        dp[nm] = v;
                        parent_i[nm] = (uint8_t)i;
                    }
                }
            }
        }
    }
    int cur = 31;
    for (int c = 4; c >= 0; --c) {
        int i = parent_i[cur];
        perm_out[c] = i;
        cur ^= (1 << i);
    }
    return dp[31];
}

static inline int64_t line_pen(int64_t s1, int64_t s2, int64_t S2, int64_t W1) {
    return W1 * std::abs(s1) + std::abs(s2 - S2);
}

struct Hit22Record {
    int matches = 20;
    int s1_matches = 10;
    int s2_matches = 10;
    int64_t s1_gap = (1LL << 60);
    int64_t s2_gap = (1LL << 60);
    std::array<int64_t, 25> grid{};
};

struct SAResult {
    int64_t S2 = 0;
    std::string subset;
    int num_tuples = 0;
    double elapsed_sec = 0.0;
    uint64_t inner_steps = 0;
    uint64_t outer_steps = 0;
    uint64_t outer_accepted = 0;
    uint64_t hits_20_raw = 0;
    uint64_t hits_20_unique = 0;
    uint64_t hits_22 = 0;
    uint64_t hits_23 = 0;
    uint64_t hits_24 = 0;
    double first_20_sec = -1.0;
    double first_22_sec = -1.0;
    int64_t best_col_pen = (1LL << 60);
    Hit22Record best_20_lifted;
    std::array<int64_t, 25> best_col_grid{};
    std::vector<Hit22Record> top_hits; // sorted best first
};

struct SAEngine {
    const TupleDB& db;
    const SqTable& sq;
    const TransversalTables& T;
    std::mt19937_64& rng;

    int64_t S2 = 0;
    int64_t W1 = 1;
    double diag_weight = 0.05; // weight of diag_pen relative to col_pen (stored as col_scale=100, diag_scale=round(100*diag_weight))
    int64_t col_scale = 100;
    int64_t diag_scale = 5;

    int32_t g[5][5]{};
    std::vector<uint8_t> in_grid;
    int64_t col_s1[5]{}, col_s2[5]{};
    int64_t diag_s1[2]{}, diag_s2[2]{};
    int64_t col_pen = 0;
    int64_t diag_pen = 0;
    int64_t cur_E = 0;

    std::array<double, 4096> neg_log_tbl{};
    std::unordered_set<uint64_t> seen_20_hashes;
    SAResult res;
    std::chrono::steady_clock::time_point t_start;

    SAEngine(const TupleDB& db_, const SqTable& sq_, const TransversalTables& T_,
             std::mt19937_64& rng_, double dw)
        : db(db_), sq(sq_), T(T_), rng(rng_), S2(db_.S2), diag_weight(dw) {
        W1 = std::max<int64_t>(2, 2 * db.B);
        col_scale = 100;
        diag_scale = (int64_t)std::llround(100.0 * diag_weight);
        in_grid.assign(db.range, 0);
        for (int i = 0; i < 4096; ++i) {
            neg_log_tbl[i] = -std::log(((double)i + 0.5) / 4096.0);
        }
        res.S2 = S2;
        res.subset = subset_name(db.subset);
        res.num_tuples = (int)db.tuples.size();
    }

    inline bool tuple_disjoint(const Tuple5& t) const {
        return !in_grid[t.v[0] + db.offset] && !in_grid[t.v[1] + db.offset] &&
               !in_grid[t.v[2] + db.offset] && !in_grid[t.v[3] + db.offset] &&
               !in_grid[t.v[4] + db.offset];
    }

    inline void mark_val(int32_t v) { in_grid[v + db.offset] = 1; }
    inline void unmark_val(int32_t v) { in_grid[v + db.offset] = 0; }

    inline bool accept_metropolis(int64_t dE, double temp) {
        if (dE <= 0) return true;
        if (temp <= 1e-9) return false;
        double thr = temp * neg_log_tbl[rng() & 4095];
        return (double)dE < thr;
    }

    void recompute_sums() {
        for (int c = 0; c < 5; ++c) {
            int64_t s1 = 0, s2 = 0;
            for (int r = 0; r < 5; ++r) {
                int64_t x = g[r][c];
                s1 += x;
                s2 += x * x;
            }
            col_s1[c] = s1;
            col_s2[c] = s2;
        }
        diag_s1[0] = diag_s2[0] = diag_s1[1] = diag_s2[1] = 0;
        for (int r = 0; r < 5; ++r) {
            int64_t a = g[r][r], b = g[r][4 - r];
            diag_s1[0] += a; diag_s2[0] += a * a;
            diag_s1[1] += b; diag_s2[1] += b * b;
        }
        col_pen = 0;
        for (int c = 0; c < 5; ++c) col_pen += line_pen(col_s1[c], col_s2[c], S2, W1);
        diag_pen = line_pen(diag_s1[0], diag_s2[0], S2, W1) +
                   line_pen(diag_s1[1], diag_s2[1], S2, W1);
        cur_E = col_scale * col_pen + diag_scale * diag_pen;
    }

    bool init_random_state() {
        int n = (int)db.tuples.size();
        if (n < 5) return false;
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::fill(in_grid.begin(), in_grid.end(), 0);
            int32_t tmp_g[5][5]{};
            bool all_ok = true;
            for (int r = 0; r < 5; ++r) {
                bool found = false;
                for (int tries = 0; tries < 500; ++tries) {
                    const auto& t = db.tuples[rng() % n];
                    if (tuple_disjoint(t)) {
                        int p[5] = {0, 1, 2, 3, 4};
                        std::shuffle(p, p + 5, rng);
                        for (int c = 0; c < 5; ++c) {
                            tmp_g[r][c] = t.v[p[c]];
                            mark_val(tmp_g[r][c]);
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    int start = (int)(rng() % n);
                    for (int k = 0; k < n; ++k) {
                        const auto& t = db.tuples[(start + k) % n];
                        if (tuple_disjoint(t)) {
                            for (int c = 0; c < 5; ++c) {
                                tmp_g[r][c] = t.v[c];
                                mark_val(tmp_g[r][c]);
                            }
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) { all_ok = false; break; }
            }
            if (all_ok) {
                for (int r = 0; r < 5; ++r)
                    for (int c = 0; c < 5; ++c)
                        g[r][c] = tmp_g[r][c];
                recompute_sums();
                return true;
            }
        }
        // Restore in_grid cleanly to existing g if all attempts failed
        std::fill(in_grid.begin(), in_grid.end(), 0);
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 5; ++c)
                mark_val(g[r][c]);
        return false;
    }

    // Canonical hash of 20/24 grid up to row permutations and col permutations
    uint64_t canonical_20_hash(const int64_t flat[25]) const {
        std::array<std::array<int64_t, 5>, 5> rows{};
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) rows[r][c] = flat[r * 5 + c];
            std::sort(rows[r].begin(), rows[r].end());
        }
        std::sort(rows.begin(), rows.end());
        uint64_t h = 14695981039346656037ULL;
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) {
                uint64_t x = (uint64_t)(rows[r][c] + 1000000LL);
                h ^= x;
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    void record_20_hit() {
        res.hits_20_raw++;
        double now_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (res.first_20_sec < 0.0) res.first_20_sec = now_sec;

        int64_t flat[25];
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 5; ++c)
                flat[r * 5 + c] = g[r][c];

        uint64_t ch = canonical_20_hash(flat);
        if (!seen_20_hashes.insert(ch).second) return;
        res.hits_20_unique++;

        TransversalEval ev = eval_120_transversals(T, flat, S2);
        if (ev.has_41_ge23 && ev.best_41_matches >= 23) {
            // Log (4,1) hit count too
            if (ev.best_41_matches >= 23) res.hits_23++;
        }
        int64_t perm_g[25];
        permute_221_to_diags(T, ev.best_p1, ev.best_p2, flat, perm_g);

        Hit22Record rec;
        rec.matches = ev.best_matches;
        rec.s1_matches = ev.best_s1_matches;
        rec.s2_matches = ev.best_s2_matches;
        rec.s1_gap = ev.min_s1_gap;
        rec.s2_gap = ev.min_s2_gap;
        for (int i = 0; i < 25; ++i) rec.grid[i] = perm_g[i];

        if (ev.best_matches >= 22) {
            res.hits_22++;
            if (res.first_22_sec < 0.0) res.first_22_sec = now_sec;
        }
        if (ev.best_matches >= 23) res.hits_23++;
        if (ev.best_matches == 24) res.hits_24++;

        auto better = [](const Hit22Record& a, const Hit22Record& b) {
            if (a.matches != b.matches) return a.matches > b.matches;
            if (a.s1_gap != b.s1_gap) return a.s1_gap < b.s1_gap;
            return a.s2_gap < b.s2_gap;
        };
        if (res.hits_20_unique == 1 || better(rec, res.best_20_lifted)) {
            res.best_20_lifted = rec;
        }
        if (ev.best_matches >= 22 || res.top_hits.size() < 5) {
            res.top_hits.push_back(rec);
            std::sort(res.top_hits.begin(), res.top_hits.end(), better);
            if (res.top_hits.size() > 12) res.top_hits.resize(12);
        }
    }

    void check_best_col() {
        if (col_pen < res.best_col_pen) {
            res.best_col_pen = col_pen;
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 5; ++c)
                    res.best_col_grid[r * 5 + c] = g[r][c];
        }
        if (col_pen == 0) {
            record_20_hit();
        }
    }

    // Fast O(1) inner SA burst: within-row column swaps (r, c1) <-> (r, c2)
    // plus paired 2-row swaps (r1, c1)<->(r1, c2) & (r2, c1)<->(r2, c2) to tunnel across S1=0 barriers
    void inner_burst(int steps, double temp) {
        static constexpr int pairs10[10][2] = {
            {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
        };
        for (int it = 0; it < steps; ++it) {
            uint64_t rbits = rng();
            if ((rbits & 7ULL) == 0ULL) {
                // Paired 2-row swap on same (c1, c2) -> keeps col_s1 near 0 when dx1 + dx2 is small!
                int r1 = (int)((rbits >> 3) % 5);
                int r2 = (r1 + 1 + (int)((rbits >> 7) % 4)) % 5;
                int pi = (int)((rbits >> 11) % 10);
                int c1 = pairs10[pi][0];
                int c2 = pairs10[pi][1];

                int64_t a1 = g[r1][c1], a2 = g[r1][c2];
                int64_t b1 = g[r2][c1], b2 = g[r2][c2];
                int64_t dx = (a2 - a1) + (b2 - b1);
                int64_t dx2 = (a2 * a2 - a1 * a1) + (b2 * b2 - b1 * b1);

                int64_t ns1_c1 = col_s1[c1] + dx, ns2_c1 = col_s2[c1] + dx2;
                int64_t ns1_c2 = col_s1[c2] - dx, ns2_c2 = col_s2[c2] - dx2;

                int64_t d_col_pen =
                    (line_pen(ns1_c1, ns2_c1, S2, W1) + line_pen(ns1_c2, ns2_c2, S2, W1)) -
                    (line_pen(col_s1[c1], col_s2[c1], S2, W1) + line_pen(col_s1[c2], col_s2[c2], S2, W1));

                int64_t d_diag_pen = 0;
                int64_t nd_s1[2] = {diag_s1[0], diag_s1[1]};
                int64_t nd_s2[2] = {diag_s2[0], diag_s2[1]};
                if (diag_scale != 0) {
                    if (c1 == r1 || c2 == r1) {
                        int64_t sgn = (c1 == r1) ? 1 : -1;
                        nd_s1[0] += sgn * (a2 - a1);
                        nd_s2[0] += sgn * (a2 * a2 - a1 * a1);
                    }
                    if (c1 == r2 || c2 == r2) {
                        int64_t sgn = (c1 == r2) ? 1 : -1;
                        nd_s1[0] += sgn * (b2 - b1);
                        nd_s2[0] += sgn * (b2 * b2 - b1 * b1);
                    }
                    if (c1 == 4 - r1 || c2 == 4 - r1) {
                        int64_t sgn = (c1 == 4 - r1) ? 1 : -1;
                        nd_s1[1] += sgn * (a2 - a1);
                        nd_s2[1] += sgn * (a2 * a2 - a1 * a1);
                    }
                    if (c1 == 4 - r2 || c2 == 4 - r2) {
                        int64_t sgn = (c1 == 4 - r2) ? 1 : -1;
                        nd_s1[1] += sgn * (b2 - b1);
                        nd_s2[1] += sgn * (b2 * b2 - b1 * b1);
                    }
                    d_diag_pen = (line_pen(nd_s1[0], nd_s2[0], S2, W1) + line_pen(nd_s1[1], nd_s2[1], S2, W1)) -
                                 (line_pen(diag_s1[0], diag_s2[0], S2, W1) + line_pen(diag_s1[1], diag_s2[1], S2, W1));
                }

                int64_t dE = col_scale * d_col_pen + diag_scale * d_diag_pen;
                res.inner_steps++;
                if (accept_metropolis(dE, temp)) {
                    g[r1][c1] = (int32_t)a2; g[r1][c2] = (int32_t)a1;
                    g[r2][c1] = (int32_t)b2; g[r2][c2] = (int32_t)b1;
                    col_s1[c1] = ns1_c1; col_s2[c1] = ns2_c1;
                    col_s1[c2] = ns1_c2; col_s2[c2] = ns2_c2;
                    if (diag_scale != 0) {
                        diag_s1[0] = nd_s1[0]; diag_s2[0] = nd_s2[0];
                        diag_s1[1] = nd_s1[1]; diag_s2[1] = nd_s2[1];
                        diag_pen += d_diag_pen;
                    } else {
                        // Keep diag_s1/s2 accurate lazily or only on 20/24; recompute_sums on outer anyway
                    }
                    col_pen += d_col_pen;
                    cur_E += dE;
                    if (col_pen <= res.best_col_pen) {
                        check_best_col();
                        if (res.hits_24 > 0) return;
                    }
                }
                continue;
            }

            int r = (int)((rbits >> 3) % 5);
            int pi = (int)((rbits >> 8) % 10);
            int c1 = pairs10[pi][0];
            int c2 = pairs10[pi][1];

            int64_t x1 = g[r][c1], x2 = g[r][c2];
            int64_t dx = x2 - x1;
            int64_t dx2 = x2 * x2 - x1 * x1;

            int64_t ns1_c1 = col_s1[c1] + dx, ns2_c1 = col_s2[c1] + dx2;
            int64_t ns1_c2 = col_s1[c2] - dx, ns2_c2 = col_s2[c2] - dx2;

            int64_t d_col_pen =
                (line_pen(ns1_c1, ns2_c1, S2, W1) + line_pen(ns1_c2, ns2_c2, S2, W1)) -
                (line_pen(col_s1[c1], col_s2[c1], S2, W1) + line_pen(col_s1[c2], col_s2[c2], S2, W1));

            int64_t d_diag_pen = 0;
            int64_t nd_s1[2] = {diag_s1[0], diag_s1[1]};
            int64_t nd_s2[2] = {diag_s2[0], diag_s2[1]};
            if (diag_scale != 0) {
                bool ch_d0 = (c1 == r || c2 == r);
                bool ch_d1 = (c1 == 4 - r || c2 == 4 - r);
                if (ch_d0) {
                    int64_t sgn = (c1 == r) ? 1 : -1;
                    nd_s1[0] += sgn * dx;
                    nd_s2[0] += sgn * dx2;
                    d_diag_pen += line_pen(nd_s1[0], nd_s2[0], S2, W1) - line_pen(diag_s1[0], diag_s2[0], S2, W1);
                }
                if (ch_d1) {
                    int64_t sgn = (c1 == 4 - r) ? 1 : -1;
                    nd_s1[1] += sgn * dx;
                    nd_s2[1] += sgn * dx2;
                    d_diag_pen += line_pen(nd_s1[1], nd_s2[1], S2, W1) - line_pen(diag_s1[1], diag_s2[1], S2, W1);
                }
            }

            int64_t dE = col_scale * d_col_pen + diag_scale * d_diag_pen;
            res.inner_steps++;
            if (accept_metropolis(dE, temp)) {
                g[r][c1] = (int32_t)x2;
                g[r][c2] = (int32_t)x1;
                col_s1[c1] = ns1_c1; col_s2[c1] = ns2_c1;
                col_s1[c2] = ns1_c2; col_s2[c2] = ns2_c2;
                if (diag_scale != 0) {
                    diag_s1[0] = nd_s1[0]; diag_s2[0] = nd_s2[0];
                    diag_s1[1] = nd_s1[1]; diag_s2[1] = nd_s2[1];
                    diag_pen += d_diag_pen;
                }
                col_pen += d_col_pen;
                cur_E += dE;
                if (col_pen <= res.best_col_pen) {
                    check_best_col();
                    if (res.hits_24 > 0) return;
                }
            }
        }
        if (diag_scale == 0) {
            // Re-sync diag sums cleanly after burst
            diag_s1[0] = diag_s2[0] = diag_s1[1] = diag_s2[1] = 0;
            for (int r = 0; r < 5; ++r) {
                int64_t a = g[r][r], b = g[r][4 - r];
                diag_s1[0] += a; diag_s2[0] += a * a;
                diag_s1[1] += b; diag_s2[1] += b * b;
            }
            diag_pen = line_pen(diag_s1[0], diag_s2[0], S2, W1) +
                       line_pen(diag_s1[1], diag_s2[1], S2, W1);
        }
    }

    // Build 5x5 cost matrix for placing tuple `t` into row `r` (already unmarked)
    // given partial sums P1[0..4], P2[0..4] and other-rows diag sums D0, D1.
    inline void build_row_cost(int r, const Tuple5& t,
                               const int64_t P1[5], const int64_t P2[5],
                               int64_t d0_s1, int64_t d0_s2,
                               int64_t d1_s1, int64_t d1_s2,
                               int64_t cost[5][5]) const {
        for (int i = 0; i < 5; ++i) {
            int64_t x = t.v[i];
            int64_t x2 = x * x;
            for (int c = 0; c < 5; ++c) {
                int64_t cp = line_pen(P1[c] + x, P2[c] + x2, S2, W1);
                int64_t dp = 0;
                if (diag_scale != 0) {
                    if (c == r) dp += line_pen(d0_s1 + x, d0_s2 + x2, S2, W1);
                    if (c == 4 - r) dp += line_pen(d1_s1 + x, d1_s2 + x2, S2, W1);
                }
                cost[i][c] = col_scale * cp + diag_scale * dp;
            }
        }
    }

    // Unmark row r and compute partial column/diag sums of the other 4 rows
    void extract_row_partial(int r, int32_t old_row[5],
                             int64_t P1[5], int64_t P2[5],
                             int64_t& d0_s1, int64_t& d0_s2,
                             int64_t& d1_s1, int64_t& d1_s2) {
        for (int c = 0; c < 5; ++c) {
            int64_t x = g[r][c];
            old_row[c] = (int32_t)x;
            unmark_val((int32_t)x);
            P1[c] = col_s1[c] - x;
            P2[c] = col_s2[c] - x * x;
        }
        int64_t x_d0 = g[r][r], x_d1 = g[r][4 - r];
        d0_s1 = diag_s1[0] - x_d0; d0_s2 = diag_s2[0] - x_d0 * x_d0;
        d1_s1 = diag_s1[1] - x_d1; d1_s2 = diag_s2[1] - x_d1 * x_d1;
    }

    void place_row_and_update(int r, const Tuple5& t, const int perm[5],
                              const int64_t P1[5], const int64_t P2[5],
                              int64_t d0_s1, int64_t d0_s2,
                              int64_t d1_s1, int64_t d1_s2) {
        for (int c = 0; c < 5; ++c) {
            int32_t x = t.v[perm[c]];
            g[r][c] = x;
            mark_val(x);
            col_s1[c] = P1[c] + x;
            col_s2[c] = P2[c] + (int64_t)x * x;
        }
        int64_t x_d0 = g[r][r], x_d1 = g[r][4 - r];
        diag_s1[0] = d0_s1 + x_d0; diag_s2[0] = d0_s2 + x_d0 * x_d0;
        diag_s1[1] = d1_s1 + x_d1; diag_s2[1] = d1_s2 + x_d1 * x_d1;
        col_pen = 0;
        for (int c = 0; c < 5; ++c) col_pen += line_pen(col_s1[c], col_s2[c], S2, W1);
        diag_pen = line_pen(diag_s1[0], diag_s2[0], S2, W1) +
                   line_pen(diag_s1[1], diag_s2[1], S2, W1);
        cur_E = col_scale * col_pen + diag_scale * diag_pen;
    }

    void restore_one_row(int r, const int32_t old_row[5],
                         const int64_t saved_cs1[5], const int64_t saved_cs2[5],
                         const int64_t saved_ds1[2], const int64_t saved_ds2[2],
                         int64_t saved_cp, int64_t saved_dp, int64_t saved_E) {
        for (int c = 0; c < 5; ++c) {
            g[r][c] = old_row[c];
            mark_val(old_row[c]);
            col_s1[c] = saved_cs1[c];
            col_s2[c] = saved_cs2[c];
        }
        diag_s1[0] = saved_ds1[0]; diag_s1[1] = saved_ds1[1];
        diag_s2[0] = saved_ds2[0]; diag_s2[1] = saved_ds2[1];
        col_pen = saved_cp;
        diag_pen = saved_dp;
        cur_E = saved_E;
    }

    // Find best candidate tuple for row `r` (already unmarked) using guided by1/pair_data + random
    bool find_best_tuple_for_row(int r, const int32_t old_row[5],
                                 const int64_t P1[5], const int64_t P2[5],
                                 int64_t d0_s1, int64_t d0_s2,
                                 int64_t d1_s1, int64_t d1_s2,
                                 bool allow_same,
                                 Tuple5& out_t, int out_perm[5], int64_t& out_E) {
        int32_t old_sorted[5];
        for (int c = 0; c < 5; ++c) old_sorted[c] = old_row[c];
        std::sort(old_sorted, old_sorted + 5);

        auto is_same_as_old = [&](const Tuple5& t) {
            for (int i = 0; i < 5; ++i) if (t.v[i] != old_sorted[i]) return false;
            return true;
        };

        // Identify target values x_c = -P1[c] that are valid & unused
        int bad_cols[5], n_bad = 0;
        int valid_targets[5], n_vt = 0;
        for (int c = 0; c < 5; ++c) {
            int64_t cp = line_pen(P1[c] + old_row[c], P2[c] + (int64_t)old_row[c] * old_row[c], S2, W1);
            if (cp > 0) bad_cols[n_bad++] = c;
            int64_t xc = -P1[c];
            if (db.in_box_allowed(xc) && !in_grid[(int)xc + db.offset] && !db.by1[(int)xc + db.offset].empty()) {
                valid_targets[n_vt++] = (int)xc;
            }
        }

        // Exact 1-row check: if all 5 -P1[c] are distinct & valid, check if they form a valid tuple!
        if (n_vt == 5) {
            int32_t cand[5];
            int64_t sq_sum = 0;
            for (int c = 0; c < 5; ++c) {
                cand[c] = (int32_t)(-P1[c]);
                sq_sum += (int64_t)cand[c] * cand[c];
            }
            if (sq_sum == S2) {
                std::sort(cand, cand + 5);
                bool all_dist = true;
                for (int i = 0; i < 4; ++i) if (cand[i] == cand[i + 1]) { all_dist = false; break; }
                if (all_dist) {
                    Tuple5 t{{cand[0], cand[1], cand[2], cand[3], cand[4]}};
                    int64_t cost[5][5];
                    build_row_cost(r, t, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2, cost);
                    out_E = solve_5bit_perm(cost, out_perm);
                    out_t = t;
                    return true;
                }
            }
        }

        int64_t best_E = (1LL << 60);
        Tuple5 best_t{};
        bool found = false;
        int64_t cost[5][5];

        auto eval_cand = [&](const Tuple5& t) {
            if (!allow_same && is_same_as_old(t)) return;
            if (!tuple_disjoint(t)) return;
            build_row_cost(r, t, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2, cost);
            int64_t e = solve_5bit_cost(cost);
            if (e < best_E) {
                best_E = e;
                best_t = t;
                found = true;
            }
        };

        // 1. Check pair_data for pairs of valid_targets (up to 3 pairs)
        if (n_vt >= 2) {
            for (int a = 0; a < n_vt && a < 3; ++a) {
                for (int b = a + 1; b < n_vt && b < 4; ++b) {
                    int x1 = valid_targets[a], x2 = valid_targets[b];
                    if (x1 == x2) continue;
                    uint32_t cnt = 0;
                    const Rem3* ptr = db.get_pair_begin(x1, x2, cnt);
                    if (cnt == 0) continue;
                    uint32_t step = (cnt > 32) ? (cnt / 32) : 1;
                    uint32_t st = (step > 1) ? (uint32_t)(rng() % step) : 0;
                    for (uint32_t k = st; k < cnt; k += step) {
                        const Rem3& rm = ptr[k];
                        if (in_grid[rm.a + db.offset] || in_grid[rm.b + db.offset] || in_grid[rm.c + db.offset]) continue;
                        int32_t arr[5] = {x1, x2, rm.a, rm.b, rm.c};
                        std::sort(arr, arr + 5);
                        Tuple5 t{{arr[0], arr[1], arr[2], arr[3], arr[4]}};
                        eval_cand(t);
                    }
                }
            }
        }

        // 2. Check by1 for up to 2 target values (preferring bad columns' targets)
        int probed = 0;
        for (int idx = 0; idx < n_bad && probed < 2; ++idx) {
            int c = bad_cols[idx];
            int64_t xc = -P1[c];
            if (!db.in_box_allowed(xc) || in_grid[(int)xc + db.offset]) continue;
            const auto& vec = db.by1[(int)xc + db.offset];
            if (vec.empty()) continue;
            probed++;
            size_t sz = vec.size();
            size_t step = (sz > 32) ? (sz / 32) : 1;
            size_t st = (step > 1) ? (rng() % step) : 0;
            for (size_t k = st; k < sz; k += step) {
                eval_cand(db.tuples[vec[k]]);
            }
        }
        if (probed == 0 && n_vt > 0) {
            int xc = valid_targets[rng() % n_vt];
            const auto& vec = db.by1[xc + db.offset];
            size_t sz = vec.size();
            size_t step = (sz > 32) ? (sz / 32) : 1;
            size_t st = (step > 1) ? (rng() % step) : 0;
            for (size_t k = st; k < sz; k += step) {
                eval_cand(db.tuples[vec[k]]);
            }
        }

        // 3. Also sample random disjoint tuples for diversity
        int n_tup = (int)db.tuples.size();
        for (int s = 0; s < 16; ++s) {
            eval_cand(db.tuples[rng() % n_tup]);
        }

        if (!found) return false;
        build_row_cost(r, best_t, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2, cost);
        out_E = solve_5bit_perm(cost, out_perm);
        out_t = best_t;
        return true;
    }

    // Outer Move Type 1: Guided 1-row replacement
    void move_guided_1row(double temp, bool random_only = false) {
        int r = (int)(rng() % 5);
        int64_t saved_cs1[5], saved_cs2[5], saved_ds1[2], saved_ds2[2];
        for (int c = 0; c < 5; ++c) { saved_cs1[c] = col_s1[c]; saved_cs2[c] = col_s2[c]; }
        saved_ds1[0] = diag_s1[0]; saved_ds1[1] = diag_s1[1];
        saved_ds2[0] = diag_s2[0]; saved_ds2[1] = diag_s2[1];
        int64_t saved_cp = col_pen, saved_dp = diag_pen, saved_E = cur_E;

        int32_t old_row[5];
        int64_t P1[5], P2[5], d0_s1, d0_s2, d1_s1, d1_s2;
        extract_row_partial(r, old_row, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2);

        Tuple5 best_t{};
        int best_perm[5]{};
        int64_t best_E = (1LL << 60);
        bool ok = false;

        if (random_only) {
            int n_tup = (int)db.tuples.size();
            int64_t cost[5][5];
            for (int s = 0; s < 12; ++s) {
                const auto& t = db.tuples[rng() % n_tup];
                if (!tuple_disjoint(t)) continue;
                build_row_cost(r, t, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2, cost);
                int perm[5];
                int64_t e = solve_5bit_perm(cost, perm);
                if (e < best_E) {
                    best_E = e;
                    best_t = t;
                    for (int c = 0; c < 5; ++c) best_perm[c] = perm[c];
                    ok = true;
                }
            }
        } else {
            ok = find_best_tuple_for_row(r, old_row, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2, false,
                                         best_t, best_perm, best_E);
        }

        res.outer_steps++;
        if (!ok) {
            restore_one_row(r, old_row, saved_cs1, saved_cs2, saved_ds1, saved_ds2, saved_cp, saved_dp, saved_E);
            return;
        }

        // Compute true total energy of proposed state
        place_row_and_update(r, best_t, best_perm, P1, P2, d0_s1, d0_s2, d1_s1, d1_s2);
        int64_t dE = cur_E - saved_E;
        if (accept_metropolis(dE, temp)) {
            res.outer_accepted++;
            if (col_pen <= res.best_col_pen) check_best_col();
        } else {
            for (int c = 0; c < 5; ++c) unmark_val(g[r][c]);
            restore_one_row(r, old_row, saved_cs1, saved_cs2, saved_ds1, saved_ds2, saved_cp, saved_dp, saved_E);
        }
    }

    // Outer Move Type 2: Partial-Row Rem3 replacement (keep 2 columns, replace 3 via pair_data)
    void move_partial_rem3(double temp) {
        int r = (int)(rng() % 5);
        // Prefer keeping columns that have 0 column error
        int exact_cols[5], n_ex = 0, other_cols[5], n_oth = 0;
        for (int c = 0; c < 5; ++c) {
            if (col_s1[c] == 0 && col_s2[c] == S2) exact_cols[n_ex++] = c;
            else other_cols[n_oth++] = c;
        }
        int c_keep1 = -1, c_keep2 = -1;
        if (n_ex >= 2) {
            int i1 = (int)(rng() % n_ex);
            int i2 = (i1 + 1 + (int)(rng() % (n_ex - 1))) % n_ex;
            c_keep1 = exact_cols[i1];
            c_keep2 = exact_cols[i2];
        } else if (n_ex == 1 && (rng() % 3 != 0)) {
            c_keep1 = exact_cols[0];
            c_keep2 = other_cols[rng() % n_oth];
        } else {
            c_keep1 = (int)(rng() % 5);
            c_keep2 = (c_keep1 + 1 + (int)(rng() % 4)) % 5;
        }

        int32_t a = g[r][c_keep1], b = g[r][c_keep2];
        uint32_t cnt = 0;
        const Rem3* ptr = db.get_pair_begin(a, b, cnt);
        if (cnt <= 1) return;

        int fc[3], fidx = 0;
        for (int c = 0; c < 5; ++c) if (c != c_keep1 && c != c_keep2) fc[fidx++] = c;

        int64_t saved_cs1[5], saved_cs2[5], saved_ds1[2], saved_ds2[2];
        for (int c = 0; c < 5; ++c) { saved_cs1[c] = col_s1[c]; saved_cs2[c] = col_s2[c]; }
        saved_ds1[0] = diag_s1[0]; saved_ds1[1] = diag_s1[1];
        saved_ds2[0] = diag_s2[0]; saved_ds2[1] = diag_s2[1];
        int64_t saved_cp = col_pen, saved_dp = diag_pen, saved_E = cur_E;

        int32_t old_row[5];
        for (int c = 0; c < 5; ++c) old_row[c] = g[r][c];
        for (int k = 0; k < 3; ++k) unmark_val(old_row[fc[k]]);

        int32_t old_tri[3] = {old_row[fc[0]], old_row[fc[1]], old_row[fc[2]]};
        std::sort(old_tri, old_tri + 3);

        int64_t P1[3], P2[3];
        for (int k = 0; k < 3; ++k) {
            int c = fc[k];
            P1[k] = col_s1[c] - old_row[c];
            P2[k] = col_s2[c] - (int64_t)old_row[c] * old_row[c];
        }
        int64_t d0_base_s1 = diag_s1[0] - old_row[r], d0_base_s2 = diag_s2[0] - (int64_t)old_row[r] * old_row[r];
        int64_t d1_base_s1 = diag_s1[1] - old_row[4 - r], d1_base_s2 = diag_s2[1] - (int64_t)old_row[4 - r] * old_row[4 - r];

        static constexpr int p3[6][3] = {
            {0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}
        };

        int64_t best_E = (1LL << 60);
        int32_t best_vals[3]{};
        bool found = false;

        uint32_t step = (cnt > 64) ? (cnt / 64) : 1;
        uint32_t st = (step > 1) ? (uint32_t)(rng() % step) : 0;

        // Constant parts of col_pen (the 2 kept columns)
        int64_t kept_cp = line_pen(col_s1[c_keep1], col_s2[c_keep1], S2, W1) +
                          line_pen(col_s1[c_keep2], col_s2[c_keep2], S2, W1);

        for (uint32_t idx = st; idx < cnt; idx += step) {
            const Rem3& rm = ptr[idx];
            if (in_grid[rm.a + db.offset] || in_grid[rm.b + db.offset] || in_grid[rm.c + db.offset]) continue;
            if (rm.a == old_tri[0] && rm.b == old_tri[1] && rm.c == old_tri[2]) continue;
            int32_t v[3] = {rm.a, rm.b, rm.c};

            // Precompute 3x3 col pen
            int64_t cp_mat[3][3];
            for (int i = 0; i < 3; ++i) {
                int64_t x = v[i], x2 = x * x;
                for (int k = 0; k < 3; ++k) {
                    cp_mat[i][k] = line_pen(P1[k] + x, P2[k] + x2, S2, W1);
                }
            }

            for (int pi = 0; pi < 6; ++pi) {
                int i0 = p3[pi][0], i1 = p3[pi][1], i2 = p3[pi][2];
                int64_t cp = kept_cp + cp_mat[i0][0] + cp_mat[i1][1] + cp_mat[i2][2];
                int64_t dp = 0;
                if (diag_scale != 0) {
                    int32_t cand_row[5] = {old_row[0], old_row[1], old_row[2], old_row[3], old_row[4]};
                    cand_row[fc[0]] = v[i0];
                    cand_row[fc[1]] = v[i1];
                    cand_row[fc[2]] = v[i2];
                    int64_t xd0 = cand_row[r], xd1 = cand_row[4 - r];
                    dp = line_pen(d0_base_s1 + xd0, d0_base_s2 + xd0 * xd0, S2, W1) +
                         line_pen(d1_base_s1 + xd1, d1_base_s2 + xd1 * xd1, S2, W1);
                }
                int64_t totE = col_scale * cp + diag_scale * dp;
                if (totE < best_E) {
                    best_E = totE;
                    best_vals[0] = v[i0];
                    best_vals[1] = v[i1];
                    best_vals[2] = v[i2];
                    found = true;
                }
            }
        }

        res.outer_steps++;
        if (!found) {
            for (int k = 0; k < 3; ++k) mark_val(old_row[fc[k]]);
            return;
        }

        int64_t dE = best_E - saved_E;
        if (accept_metropolis(dE, temp)) {
            res.outer_accepted++;
            for (int k = 0; k < 3; ++k) {
                g[r][fc[k]] = best_vals[k];
                mark_val(best_vals[k]);
                col_s1[fc[k]] = P1[k] + best_vals[k];
                col_s2[fc[k]] = P2[k] + (int64_t)best_vals[k] * best_vals[k];
            }
            diag_s1[0] = d0_base_s1 + g[r][r];
            diag_s2[0] = d0_base_s2 + (int64_t)g[r][r] * g[r][r];
            diag_s1[1] = d1_base_s1 + g[r][4 - r];
            diag_s2[1] = d1_base_s2 + (int64_t)g[r][4 - r] * g[r][4 - r];
            col_pen = kept_cp;
            for (int k = 0; k < 3; ++k) col_pen += line_pen(col_s1[fc[k]], col_s2[fc[k]], S2, W1);
            diag_pen = line_pen(diag_s1[0], diag_s2[0], S2, W1) + line_pen(diag_s1[1], diag_s2[1], S2, W1);
            cur_E = col_scale * col_pen + diag_scale * diag_pen;
            if (col_pen <= res.best_col_pen) check_best_col();
        } else {
            for (int k = 0; k < 3; ++k) mark_val(old_row[fc[k]]);
            (void)saved_cs1; (void)saved_cs2; (void)saved_ds1; (void)saved_ds2; (void)saved_cp; (void)saved_dp;
        }
    }

    // Exact 2-row finish check given unmarked r1, r2 and D1[c] = -(sum of other 3), D2[c] = S2 - sum_sq(other 3)
    bool try_exact_2row_finish(int r1, int r2, const int64_t D1[5], const int64_t D2[5]) {
        int32_t u[5], v[5];
        for (int c = 0; c < 5; ++c) {
            int64_t disc = 2 * D2[c] - D1[c] * D1[c];
            if (disc <= 0) return false;
            int32_t d = sq.isqrt_pos(disc);
            if (d <= 0) return false;
            if (((D1[c] - d) & 1) != 0) return false;
            int64_t a = (D1[c] - d) / 2;
            int64_t b = (D1[c] + d) / 2;
            if (!db.in_box_allowed(a) || !db.in_box_allowed(b)) return false;
            if (in_grid[(int)a + db.offset] || in_grid[(int)b + db.offset]) return false;
            u[c] = (int32_t)a;
            v[c] = (int32_t)b;
        }
        // Check all 10 entries distinct
        int32_t all10[10];
        for (int c = 0; c < 5; ++c) { all10[2 * c] = u[c]; all10[2 * c + 1] = v[c]; }
        std::sort(all10, all10 + 10);
        for (int i = 0; i < 9; ++i) if (all10[i] == all10[i + 1]) return false;

        // Check 16 choices (bit 4 fixed to 0 by symmetry of r1 <-> r2)
        for (int mask = 0; mask < 16; ++mask) {
            int64_t s1_a = 0, s2_a = 0;
            for (int c = 0; c < 5; ++c) {
                int32_t x = ((mask >> c) & 1) ? v[c] : u[c];
                s1_a += x;
                s2_a += (int64_t)x * x;
            }
            if (s1_a == 0 && s2_a == S2) {
                for (int c = 0; c < 5; ++c) {
                    int32_t x1 = ((mask >> c) & 1) ? v[c] : u[c];
                    int32_t x2 = ((mask >> c) & 1) ? u[c] : v[c];
                    g[r1][c] = x1;
                    g[r2][c] = x2;
                    mark_val(x1);
                    mark_val(x2);
                }
                recompute_sums();
                check_best_col();
                return true;
            }
        }
        return false;
    }

    // Outer Move Type 3: 2-Row Ruin & Guided Recreate (free or 1-col preserving)
    void move_2row_guided(double temp) {
        int r1 = (int)(rng() % 5);
        int r2 = (r1 + 1 + (int)(rng() % 4)) % 5;

        int64_t saved_cs1[5], saved_cs2[5], saved_ds1[2], saved_ds2[2];
        for (int c = 0; c < 5; ++c) { saved_cs1[c] = col_s1[c]; saved_cs2[c] = col_s2[c]; }
        saved_ds1[0] = diag_s1[0]; saved_ds1[1] = diag_s1[1];
        saved_ds2[0] = diag_s2[0]; saved_ds2[1] = diag_s2[1];
        int64_t saved_cp = col_pen, saved_dp = diag_pen, saved_E = cur_E;

        int32_t old1[5], old2[5];
        for (int c = 0; c < 5; ++c) {
            old1[c] = g[r1][c];
            old2[c] = g[r2][c];
        }

        // Compute residual D1, D2 of the other 3 rows
        int64_t D1[5], D2[5];
        for (int c = 0; c < 5; ++c) {
            int64_t s1_12 = (int64_t)old1[c] + old2[c];
            int64_t s2_12 = (int64_t)old1[c] * old1[c] + (int64_t)old2[c] * old2[c];
            D1[c] = -(col_s1[c] - s1_12);
            D2[c] = S2 - (col_s2[c] - s2_12);
            unmark_val(old1[c]);
            unmark_val(old2[c]);
        }

        res.outer_steps++;

        // Exact 2-row finish check first!
        if (try_exact_2row_finish(r1, r2, D1, D2)) {
            res.outer_accepted++;
            return;
        }

        auto restore_2row = [&]() {
            for (int c = 0; c < 5; ++c) {
                g[r1][c] = old1[c];
                g[r2][c] = old2[c];
                mark_val(old1[c]);
                mark_val(old2[c]);
                col_s1[c] = saved_cs1[c];
                col_s2[c] = saved_cs2[c];
            }
            diag_s1[0] = saved_ds1[0]; diag_s1[1] = saved_ds1[1];
            diag_s2[0] = saved_ds2[0]; diag_s2[1] = saved_ds2[1];
            col_pen = saved_cp;
            diag_pen = saved_dp;
            cur_E = saved_E;
        };

        // 40% chance: 1-column preserving exchange + re-complete if at least 1 exact column exists
        int exact_cols[5], n_ex = 0;
        for (int c = 0; c < 5; ++c) if (saved_cs1[c] == 0 && saved_cs2[c] == S2) exact_cols[n_ex++] = c;

        bool do_col_pres = (n_ex > 0 && (rng() % 10 < 5));
        if (do_col_pres) {
            int c0 = exact_cols[rng() % n_ex];
            int32_t k1 = old1[c0], k2 = old2[c0];
            if (rng() % 2 == 0) std::swap(k1, k2); // swap across rows in col c0!
            mark_val(k1);
            mark_val(k2);
            const auto& vec1 = db.by1[k1 + db.offset];
            const auto& vec2 = db.by1[k2 + db.offset];
            if (vec1.empty() || vec2.empty()) {
                unmark_val(k1); unmark_val(k2);
                restore_2row();
                return;
            }
            // Pick best candidate for r1 among <= 24 samples from vec1 using 2-row feasibility
            int fc[4], fi = 0;
            for (int c = 0; c < 5; ++c) if (c != c0) fc[fi++] = c;
            int64_t best_r1_sc = (1LL << 60);
            Tuple5 chosen_t1{};
            int chosen_p1[4]{};
            bool ok1 = false;

            size_t sz1 = vec1.size();
            size_t step1 = (sz1 > 24) ? (sz1 / 24) : 1;
            size_t st1 = (step1 > 1) ? (rng() % step1) : 0;
            static constexpr int p4[24][4] = {
                {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
                {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
                {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
                {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
            };
            for (size_t idx = st1; idx < sz1; idx += step1) {
                const auto& t = db.tuples[vec1[idx]];
                // Check disjoint except k1
                bool ov = false;
                int32_t rem4[4];
                int ri = 0;
                for (int i = 0; i < 5; ++i) {
                    if (t.v[i] == k1) continue;
                    if (in_grid[t.v[i] + db.offset]) { ov = true; break; }
                    rem4[ri++] = t.v[i];
                }
                if (ov || ri != 4) continue;
                int64_t m4[4][4];
                for (int i = 0; i < 4; ++i) {
                    int64_t x = rem4[i], x2 = x * x;
                    for (int k = 0; k < 4; ++k) {
                        int c = fc[k];
                        int64_t y = D1[c] - x;
                        int64_t valid_pen = (db.in_box_allowed(y) && !in_grid[(int)y + db.offset] && y != x) ? 0 : (W1 * 20);
                        m4[i][k] = valid_pen + std::abs(x2 + y * y - D2[c]);
                    }
                }
                for (int pi = 0; pi < 24; ++pi) {
                    int64_t sc = m4[p4[pi][0]][0] + m4[p4[pi][1]][1] + m4[p4[pi][2]][2] + m4[p4[pi][3]][3];
                    if (sc < best_r1_sc) {
                        best_r1_sc = sc;
                        chosen_t1 = t;
                        for (int k = 0; k < 4; ++k) chosen_p1[k] = p4[pi][k];
                        ok1 = true;
                    }
                }
            }
            if (!ok1) {
                unmark_val(k1); unmark_val(k2);
                restore_2row();
                return;
            }
            // Place r1
            int32_t rem4_1[4];
            int ri = 0;
            for (int i = 0; i < 5; ++i) if (chosen_t1.v[i] != k1) rem4_1[ri++] = chosen_t1.v[i];
            g[r1][c0] = k1;
            for (int k = 0; k < 4; ++k) {
                g[r1][fc[k]] = rem4_1[chosen_p1[k]];
                mark_val(g[r1][fc[k]]);
            }

            // Now pick best disjoint tuple from vec2 for r2
            int64_t P1_2[4], P2_2[4];
            for (int k = 0; k < 4; ++k) {
                int c = fc[k];
                P1_2[k] = -(D1[c] - g[r1][c]);
                P2_2[k] = S2 - (D2[c] - (int64_t)g[r1][c] * g[r1][c]);
            }
            int64_t best_r2_cp = (1LL << 60);
            int32_t best_rem4_2[4]{};
            int best_p2[4]{};
            bool ok2 = false;
            size_t sz2 = vec2.size();
            size_t step2 = (sz2 > 48) ? (sz2 / 48) : 1;
            size_t st2 = (step2 > 1) ? (rng() % step2) : 0;
            for (size_t idx = st2; idx < sz2; idx += step2) {
                const auto& t = db.tuples[vec2[idx]];
                bool ov = false;
                int32_t rem4[4];
                int rj = 0;
                for (int i = 0; i < 5; ++i) {
                    if (t.v[i] == k2) continue;
                    if (in_grid[t.v[i] + db.offset]) { ov = true; break; }
                    rem4[rj++] = t.v[i];
                }
                if (ov || rj != 4) continue;
                int64_t m4[4][4];
                for (int i = 0; i < 4; ++i) {
                    int64_t x = rem4[i], x2 = x * x;
                    for (int k = 0; k < 4; ++k) {
                        m4[i][k] = line_pen(P1_2[k] + x, P2_2[k] + x2, S2, W1);
                    }
                }
                for (int pi = 0; pi < 24; ++pi) {
                    int64_t sc = m4[p4[pi][0]][0] + m4[p4[pi][1]][1] + m4[p4[pi][2]][2] + m4[p4[pi][3]][3];
                    if (sc < best_r2_cp) {
                        best_r2_cp = sc;
                        for (int k = 0; k < 4; ++k) { best_rem4_2[k] = rem4[p4[pi][k]]; }
                        best_p2[0] = pi;
                        ok2 = true;
                    }
                }
            }
            (void)best_p2;
            if (!ok2) {
                for (int c = 0; c < 5; ++c) unmark_val(g[r1][c]);
                unmark_val(k2);
                restore_2row();
                return;
            }
            g[r2][c0] = k2;
            for (int k = 0; k < 4; ++k) {
                g[r2][fc[k]] = best_rem4_2[k];
                mark_val(g[r2][fc[k]]);
            }
            recompute_sums();
            int64_t dE = cur_E - saved_E;
            if (accept_metropolis(dE, temp)) {
                res.outer_accepted++;
                if (col_pen <= res.best_col_pen) check_best_col();
            } else {
                for (int c = 0; c < 5; ++c) { unmark_val(g[r1][c]); unmark_val(g[r2][c]); }
                restore_2row();
            }
            return;
        }

        // Free 2-Row Guided Replacement:
        // Score candidate tuples for r1 by pair feasibility against (D1[c], D2[c])
        int64_t best_r1_sc = (1LL << 60);
        Tuple5 best_t1{};
        int best_perm1[5]{};
        bool ok1 = false;
        int64_t cost[5][5];

        // Gather guided candidates from exact square roots of 2*D2[c] - D1[c]^2
        struct CandT1 { int64_t sc; Tuple5 t; };
        std::vector<CandT1> cands_t1;
        auto push_t1 = [&](const Tuple5& t) {
            if (!tuple_disjoint(t)) return;
            for (int i = 0; i < 5; ++i) {
                int64_t x = t.v[i], x2 = x * x;
                for (int c = 0; c < 5; ++c) {
                    int64_t y = D1[c] - x;
                    int64_t pen = (db.in_box_allowed(y) && !in_grid[(int)y + db.offset] && y != x) ? 0 : (W1 * 20);
                    cost[i][c] = pen + std::abs(x2 + y * y - D2[c]);
                }
            }
            int64_t sc = solve_5bit_cost(cost);
            cands_t1.push_back({sc, t});
        };
        struct ExactRootCol { int c; int32_t rA, rB; };
        std::vector<ExactRootCol> root_cols;
        for (int c = 0; c < 5; ++c) {
            int64_t disc = 2 * D2[c] - D1[c] * D1[c];
            int32_t d = sq.isqrt_nonneg(disc);
            if (d >= 0 && (((D1[c] - d) & 1) == 0)) {
                int64_t rA = (D1[c] - d) / 2;
                int64_t rB = (D1[c] + d) / 2;
                if (rA != rB && db.in_box_allowed(rA) && db.in_box_allowed(rB) &&
                    !in_grid[(int)rA + db.offset] && !in_grid[(int)rB + db.offset]) {
                    root_cols.push_back({c, (int32_t)rA, (int32_t)rB});
                }
                if (db.in_box_allowed(rA) && !in_grid[(int)rA + db.offset]) {
                    const auto& vec = db.by1[(int)rA + db.offset];
                    size_t sz = vec.size();
                    size_t step = (sz > 10) ? (sz / 10) : 1;
                    size_t st = (step > 1) ? (rng() % step) : 0;
                    for (size_t k = st; k < sz; k += step) push_t1(db.tuples[vec[k]]);
                }
                if (rB != rA && db.in_box_allowed(rB) && !in_grid[(int)rB + db.offset]) {
                    const auto& vec = db.by1[(int)rB + db.offset];
                    size_t sz = vec.size();
                    size_t step = (sz > 10) ? (sz / 10) : 1;
                    size_t st = (step > 1) ? (rng() % step) : 0;
                    for (size_t k = st; k < sz; k += step) push_t1(db.tuples[vec[k]]);
                }
            }
        }
        // If >= 2 columns have exact root pairs, probe pair_data for pairs of exact roots!
        if (root_cols.size() >= 2) {
            for (size_t i = 0; i < root_cols.size() && i < 3; ++i) {
                for (size_t j = i + 1; j < root_cols.size() && j < 4; ++j) {
                    int32_t u_opts[2] = {root_cols[i].rA, root_cols[i].rB};
                    int32_t v_opts[2] = {root_cols[j].rA, root_cols[j].rB};
                    for (int a = 0; a < 2; ++a) {
                        for (int b = 0; b < 2; ++b) {
                            int32_t u = u_opts[a], v = v_opts[b];
                            if (u == v) continue;
                            uint32_t cnt = 0;
                            const Rem3* ptr = db.get_pair_begin(u, v, cnt);
                            uint32_t step = (cnt > 12) ? (cnt / 12) : 1;
                            uint32_t st = (step > 1) ? (uint32_t)(rng() % step) : 0;
                            for (uint32_t k = st; k < cnt; k += step) {
                                const Rem3& rm = ptr[k];
                                if (in_grid[rm.a + db.offset] || in_grid[rm.b + db.offset] || in_grid[rm.c + db.offset]) continue;
                                int32_t arr[5] = {u, v, rm.a, rm.b, rm.c};
                                std::sort(arr, arr + 5);
                                push_t1(Tuple5{{arr[0], arr[1], arr[2], arr[3], arr[4]}});
                            }
                        }
                    }
                }
            }
        }
        int n_tup = (int)db.tuples.size();
        for (int s = 0; s < 16; ++s) push_t1(db.tuples[rng() % n_tup]);

        if (cands_t1.empty()) {
            restore_2row();
            return;
        }
        std::sort(cands_t1.begin(), cands_t1.end(), [](const CandT1& a, const CandT1& b) {
            return a.sc < b.sc;
        });
        size_t pick_pool = (rng() % 3 == 0) ? std::min<size_t>(4, cands_t1.size()) : 1;
        best_t1 = cands_t1[rng() % pick_pool].t;
        (void)best_r1_sc;
        (void)ok1;

        // Reconstruct best_perm1 and place r1
        for (int i = 0; i < 5; ++i) {
            int64_t x = best_t1.v[i], x2 = x * x;
            for (int c = 0; c < 5; ++c) {
                int64_t y = D1[c] - x;
                int64_t pen = (db.in_box_allowed(y) && !in_grid[(int)y + db.offset] && y != x) ? 0 : (W1 * 20);
                cost[i][c] = pen + std::abs(x2 + y * y - D2[c]);
            }
        }
        solve_5bit_perm(cost, best_perm1);
        for (int c = 0; c < 5; ++c) {
            g[r1][c] = best_t1.v[best_perm1[c]];
            mark_val(g[r1][c]);
        }

        // Now complete r2 using find_best_tuple_for_row against the 4 rows!
        int64_t P1_2[5], P2_2[5];
        for (int c = 0; c < 5; ++c) {
            P1_2[c] = -(D1[c] - g[r1][c]);
            P2_2[c] = S2 - (D2[c] - (int64_t)g[r1][c] * g[r1][c]);
        }
        int64_t d0_s1 = 0, d0_s2 = 0, d1_s1 = 0, d1_s2 = 0;
        for (int r = 0; r < 5; ++r) {
            if (r == r2) continue;
            int64_t a = g[r][r], b = g[r][4 - r];
            d0_s1 += a; d0_s2 += a * a;
            d1_s1 += b; d1_s2 += b * b;
        }
        Tuple5 best_t2{};
        int best_perm2[5]{};
        int64_t best_E2 = (1LL << 60);
        bool ok2 = find_best_tuple_for_row(r2, old2, P1_2, P2_2, d0_s1, d0_s2, d1_s1, d1_s2, true,
                                           best_t2, best_perm2, best_E2);
        if (!ok2) {
            for (int c = 0; c < 5; ++c) unmark_val(g[r1][c]);
            restore_2row();
            return;
        }
        for (int c = 0; c < 5; ++c) {
            g[r2][c] = best_t2.v[best_perm2[c]];
            mark_val(g[r2][c]);
        }
        recompute_sums();
        int64_t dE = cur_E - saved_E;
        if (accept_metropolis(dE, temp)) {
            res.outer_accepted++;
            if (col_pen <= res.best_col_pen) check_best_col();
        } else {
            for (int c = 0; c < 5; ++c) { unmark_val(g[r1][c]); unmark_val(g[r2][c]); }
            restore_2row();
        }
    }

    void check_all_2row_finishes() {
        for (int r1 = 0; r1 < 5; ++r1) {
            for (int r2 = r1 + 1; r2 < 5; ++r2) {
                int32_t old1[5], old2[5];
                int64_t D1[5], D2[5];
                for (int c = 0; c < 5; ++c) {
                    old1[c] = g[r1][c];
                    old2[c] = g[r2][c];
                    int64_t s1_12 = (int64_t)old1[c] + old2[c];
                    int64_t s2_12 = (int64_t)old1[c] * old1[c] + (int64_t)old2[c] * old2[c];
                    D1[c] = -(col_s1[c] - s1_12);
                    D2[c] = S2 - (col_s2[c] - s2_12);
                    unmark_val(old1[c]);
                    unmark_val(old2[c]);
                }
                if (try_exact_2row_finish(r1, r2, D1, D2)) return;
                for (int c = 0; c < 5; ++c) {
                    mark_val(old1[c]);
                    mark_val(old2[c]);
                }
            }
        }
    }

    bool check_inv() const {
        int32_t vals[25];
        int vi = 0;
        for (int r = 0; r < 5; ++r) {
            int64_t s1 = 0, s2 = 0;
            for (int c = 0; c < 5; ++c) {
                int32_t x = g[r][c];
                if (!db.in_box_allowed(x)) return false;
                vals[vi++] = x;
                s1 += x;
                s2 += (int64_t)x * x;
            }
            if (s1 != 0 || s2 != S2) return false;
        }
        std::sort(vals, vals + 25);
        for (int i = 0; i < 24; ++i) if (vals[i] == vals[i + 1]) return false;
        return true;
    }

    // Run multi-restart SA for max_sec
    void run(double max_sec, int inner_burst_steps = 120) {
        t_start = std::chrono::steady_clock::now();
        if (db.tuples.size() < 5) {
            res.elapsed_sec = 0.0;
            return;
        }

        // Temperature scale normalized to col_scale * S2
        double T_high_outer = (double)col_scale * (double)S2 * 0.12;
        double T_low_outer  = (double)col_scale * (double)W1 * 0.30;
        double T_high_inner = (double)col_scale * (double)S2 * 0.08;
        double T_low_inner  = (double)col_scale * (double)W1 * 0.18;

        int episode = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (elapsed >= max_sec || res.hits_24 > 0) break;

            if (!init_random_state()) break;
            if (col_pen <= res.best_col_pen) check_best_col();

            int64_t ep_best_col_pen = col_pen;
            int stagnant = 0;
            int max_outer_ep = 1200;

            for (int step = 0; step < max_outer_ep; ++step) {
                if ((step & 15) == 0) {
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    if (elapsed >= max_sec || res.hits_24 > 0) break;
                }
                double frac = (double)step / (double)max_outer_ep;
                double temp_out = T_high_outer * std::pow(T_low_outer / std::max(1.0, T_high_outer), frac);
                double temp_in  = T_high_inner * std::pow(T_low_inner / std::max(1.0, T_high_inner), frac);

                inner_burst(inner_burst_steps, temp_in);
                if (res.hits_24 > 0) break;

                uint64_t r_op = rng() % 100;
                if (r_op < 38) {
                    move_guided_1row(temp_out, false);
                } else if (r_op < 60) {
                    move_partial_rem3(temp_out);
                } else if (r_op < 90) {
                    move_2row_guided(temp_out);
                } else {
                    move_guided_1row(temp_out, true);
                }

                if (col_pen < ep_best_col_pen) {
                    ep_best_col_pen = col_pen;
                    stagnant = 0;
                } else {
                    stagnant++;
                }

                if (col_pen > 0 && col_pen <= 3 * S2 && (stagnant == 25 || stagnant == 75)) {
                    check_all_2row_finishes();
                }

                // If we hit 20/24, explore briefly around it then restart fresh episode to find diverse 20/24s
                if (col_pen == 0) {
                    inner_burst(250, temp_in * 0.5);
                    break;
                } else if (frac >= 0.45 && stagnant >= 200) {
                    break;
                }
            }
            episode++;
        }
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    }
};

static bool verify_invariants(const SAEngine& eng) {
    // Verify 25 distinct, allowed, in [-B, B], all 5 rows S1=0, S2=S2, sums match
    std::vector<int> vals;
    for (int r = 0; r < 5; ++r) {
        int64_t s1 = 0, s2 = 0;
        for (int c = 0; c < 5; ++c) {
            int32_t x = eng.g[r][c];
            if (!eng.db.in_box_allowed(x)) {
                std::cerr << "INV_FAIL: not allowed x=" << x << " at (" << r << "," << c << ")\n";
                return false;
            }
            vals.push_back(x);
            s1 += x;
            s2 += (int64_t)x * x;
        }
        if (s1 != 0 || s2 != eng.S2) {
            std::cerr << "INV_FAIL: row " << r << " s1=" << s1 << " s2=" << s2 << " target=" << eng.S2 << "\n";
            return false;
        }
    }
    std::sort(vals.begin(), vals.end());
    for (int i = 0; i < 24; ++i) {
        if (vals[i] == vals[i + 1]) {
            std::cerr << "INV_FAIL: duplicate " << vals[i] << "\n";
            return false;
        }
    }
    return true;
}

static void print_result_json(const SAResult& r, std::ostream& os) {
    os << "{";
    os << "\"s2\":" << r.S2 << ",";
    os << "\"subset\":\"" << r.subset << "\",";
    os << "\"num_tuples\":" << r.num_tuples << ",";
    os << "\"elapsed_sec\":" << std::fixed << std::setprecision(4) << r.elapsed_sec << ",";
    os << "\"inner_steps\":" << r.inner_steps << ",";
    os << "\"outer_steps\":" << r.outer_steps << ",";
    os << "\"outer_accepted\":" << r.outer_accepted << ",";
    os << "\"hits_20_raw\":" << r.hits_20_raw << ",";
    os << "\"hits_20_unique\":" << r.hits_20_unique << ",";
    os << "\"hits_22\":" << r.hits_22 << ",";
    os << "\"hits_23\":" << r.hits_23 << ",";
    os << "\"hits_24\":" << r.hits_24 << ",";
    os << "\"first_20_sec\":" << r.first_20_sec << ",";
    os << "\"first_22_sec\":" << r.first_22_sec << ",";
    os << "\"best_col_pen\":" << r.best_col_pen << ",";
    if (r.hits_20_unique > 0) {
        os << "\"best_lifted\":{\"matches\":" << r.best_20_lifted.matches
           << ",\"s1_matches\":" << r.best_20_lifted.s1_matches
           << ",\"s2_matches\":" << r.best_20_lifted.s2_matches
           << ",\"s1_gap\":" << r.best_20_lifted.s1_gap
           << ",\"s2_gap\":" << r.best_20_lifted.s2_gap
           << ",\"grid\":" << flat_grid_to_json(r.best_20_lifted.grid.data()) << "}";
    } else {
        os << "\"best_lifted\":null,\"best_col_grid\":" << flat_grid_to_json(r.best_col_grid.data());
    }
    os << "}";
}

int main(int argc, char** argv) {
    int64_t s2 = 1090;
    std::string subset_str = "all";
    double max_sec = 10.0;
    uint64_t seed = 42;
    double diag_weight = 0.05;
    int inner_burst = 120;
    std::string out_json = "";
    bool do_self_test = false;
    bool do_rank_mod5 = false;
    int64_t rank_min = 300000, rank_max = 2000000;
    std::string s2_list_str = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--s2" && i + 1 < argc) s2 = std::stoll(argv[++i]);
        else if (arg == "--s2-list" && i + 1 < argc) s2_list_str = argv[++i];
        else if (arg == "--subset" && i + 1 < argc) subset_str = argv[++i];
        else if (arg == "--time" && i + 1 < argc) max_sec = std::stod(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--diag-weight" && i + 1 < argc) diag_weight = std::stod(argv[++i]);
        else if (arg == "--inner-burst" && i + 1 < argc) inner_burst = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (arg == "--self-test") do_self_test = true;
        else if (arg == "--rank-mod5") do_rank_mod5 = true;
        else if (arg == "--rank-min" && i + 1 < argc) rank_min = std::stoll(argv[++i]);
        else if (arg == "--rank-max" && i + 1 < argc) rank_max = std::stoll(argv[++i]);
        else {
            std::cerr << "Unknown arg: " << arg << "\n";
            return 2;
        }
    }

    TransversalTables T = build_transversal_tables();

    if (do_self_test) {
        SqTable sq;
        sq.init(20000);
        TupleDB db;
        db.build(1090, SubsetType::ALL, sq, true);
        std::mt19937_64 rng(123);
        SAEngine eng(db, sq, T, rng, 0.05);
        eng.run(0.5, 100);
        if (!verify_invariants(eng)) {
            std::cerr << "SELF_TEST_FAIL: invariant violated\n";
            return 1;
        }
        std::cout << "SELF_TEST_PASS tuples=" << db.tuples.size()
                  << " hits_20=" << eng.res.hits_20_unique
                  << " hits_22=" << eng.res.hits_22 << "\n";
        return 0;
    }

    if (do_rank_mod5) {
        SqTable sq;
        sq.init(2 * rank_max + 100);
        struct RankItem { int64_t s2; int B; int cnt; double ratio; };
        auto scan_mod = [&](SubsetType st, int rem) {
            std::vector<RankItem> items;
            int64_t start = ((rank_min + 49) / 50) * 50 + rem;
            if (start < rank_min) start += 50;
            // Sample step or all? If range is 1.7M with step 50 -> 34000 values.
            // Let's sample a dense grid or all with step 50? 34000 * 1ms = 34s.
            // Better: step 50 for [300k, 600k], or step 150/250 across [300k, 2M] + refine!
            int64_t step = 1550; // alternates 0 mod 4 and 2 mod 4 across [300k, 2M]!
            for (int64_t x = start; x <= rank_max; x += step) {
                TupleDB db;
                db.build(x, st, sq, false);
                int cnt = (int)db.tuples.size();
                items.push_back({x, db.B, cnt, (double)cnt / (double)x});
            }
            std::sort(items.begin(), items.end(), [](const RankItem& a, const RankItem& b) {
                return a.cnt > b.cnt;
            });
            std::vector<RankItem> by_ratio = items;
            std::sort(by_ratio.begin(), by_ratio.end(), [](const RankItem& a, const RankItem& b) {
                return a.ratio > b.ratio;
            });
            std::cout << "\"" << subset_name(st) << "\":{\"top_count\":[";
            for (size_t i = 0; i < std::min<size_t>(10, items.size()); ++i) {
                if (i) std::cout << ",";
                std::cout << "{\"s2\":" << items[i].s2 << ",\"B\":" << items[i].B
                          << ",\"tuples\":" << items[i].cnt << ",\"ratio\":" << std::fixed << std::setprecision(6) << items[i].ratio << "}";
            }
            std::cout << "],\"top_ratio\":[";
            for (size_t i = 0; i < std::min<size_t>(10, by_ratio.size()); ++i) {
                if (i) std::cout << ",";
                std::cout << "{\"s2\":" << by_ratio[i].s2 << ",\"B\":" << by_ratio[i].B
                          << ",\"tuples\":" << by_ratio[i].cnt << ",\"ratio\":" << std::fixed << std::setprecision(6) << by_ratio[i].ratio << "}";
            }
            std::cout << "]}";
        };
        std::cout << "{";
        scan_mod(SubsetType::MOD5_1, 20);
        std::cout << ",";
        scan_mod(SubsetType::MOD5_2, 30);
        std::cout << "}\n";
        return 0;
    }

    SubsetType st = parse_subset(subset_str);
    std::vector<int64_t> s2_list;
    if (!s2_list_str.empty()) {
        std::stringstream ss(s2_list_str);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) s2_list.push_back(std::stoll(tok));
        }
    } else {
        s2_list.push_back(s2);
    }

    int64_t max_s2 = *std::max_element(s2_list.begin(), s2_list.end());
    SqTable sq;
    sq.init(2 * max_s2 + 100);

    std::vector<SAResult> results;
    double per_s2_time = max_sec / (double)s2_list.size();

    for (size_t idx = 0; idx < s2_list.size(); ++idx) {
        int64_t cur_s2 = s2_list[idx];
        TupleDB db;
        db.build(cur_s2, st, sq, true);
        std::mt19937_64 rng(seed + idx * 1000003ULL);
        SAEngine eng(db, sq, T, rng, diag_weight);
        eng.run(per_s2_time, inner_burst);
        if (!verify_invariants(eng) && db.tuples.size() >= 5) {
            std::cerr << "ERROR: invariant check failed on S2=" << cur_s2 << "\n";
            return 1;
        }
        results.push_back(eng.res);

        std::cerr << "[S2=" << cur_s2 << " (" << subset_name(st) << ")] tuples=" << db.tuples.size()
                  << " t=" << std::fixed << std::setprecision(2) << eng.res.elapsed_sec << "s"
                  << " inner=" << eng.res.inner_steps << " outer=" << eng.res.outer_steps
                  << " 20u=" << eng.res.hits_20_unique << " 22=" << eng.res.hits_22
                  << " 23=" << eng.res.hits_23 << " 24=" << eng.res.hits_24
                  << " best_cp=" << eng.res.best_col_pen;
        if (eng.res.hits_20_unique > 0) {
            std::cerr << " best_lifted=" << eng.res.best_20_lifted.matches << "/24"
                      << " (s1g=" << eng.res.best_20_lifted.s1_gap
                      << ",s2g=" << eng.res.best_20_lifted.s2_gap << ")";
        }
        std::cerr << "\n";
    }

    std::ostringstream out_ss;
    if (results.size() == 1) {
        print_result_json(results[0], out_ss);
    } else {
        out_ss << "[";
        for (size_t i = 0; i < results.size(); ++i) {
            if (i) out_ss << ",";
            print_result_json(results[i], out_ss);
        }
        out_ss << "]";
    }
    out_ss << "\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << out_ss.str();
    } else {
        std::cout << out_ss.str();
    }
    return 0;
}
