// Round 12 Track A: Exact 11x11 Jacobian minors modulo grevlex GB of C_56 subset P^12.
// Strictly single-threaded.
// Input: nvars p ngb nF
//   ngb polynomials (Grevlex GB)
//   nF quadratic polynomials F_0..F_{nF-1}
// Output: C(nvars, nF) exact nF x nF minors of (dF_r / dz_c) reduced modulo GB.
// Build: g++ -O3 -std=c++17 -march=native c56_smooth_check.cpp -o c56_smooth_check

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <unordered_map>
#include <vector>

using namespace std;

static constexpr int MAXV = 16;

struct Mon {
    uint8_t e[MAXV];
    uint16_t deg;
    bool operator==(const Mon& o) const {
        return std::memcmp(e, o.e, MAXV) == 0;
    }
};

struct MonHash {
    size_t operator()(const Mon& m) const noexcept {
        uint64_t a0, a1;
        std::memcpy(&a0, m.e, 8);
        std::memcpy(&a1, m.e + 8, 8);
        uint64_t h = a0 ^ (a1 * 0x9e3779b97f4a7c15ULL);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return (size_t)h;
    }
};

static inline bool mon_gt(const Mon& a, const Mon& b, int nv) {
    if (a.deg != b.deg) return a.deg > b.deg;
    for (int i = nv - 1; i >= 0; --i) {
        if (a.e[i] != b.e[i]) return a.e[i] < b.e[i];
    }
    return false;
}

static inline bool mon_divides(const Mon& a, const Mon& b, int nv) {
    for (int i = 0; i < nv; ++i) if (a.e[i] > b.e[i]) return false;
    return true;
}

static inline Mon mon_mul(const Mon& a, const Mon& b, int nv) {
    Mon r{};
    r.deg = a.deg + b.deg;
    for (int i = 0; i < nv; ++i) r.e[i] = a.e[i] + b.e[i];
    return r;
}

static inline Mon mon_div(const Mon& a, const Mon& b, int nv) {
    Mon r{};
    r.deg = a.deg - b.deg;
    for (int i = 0; i < nv; ++i) r.e[i] = a.e[i] - b.e[i];
    return r;
}

struct Term {
    Mon m;
    uint32_t c;
};
using Poly = vector<Term>;

static uint32_t mod_inv(uint64_t a, uint64_t p) {
    uint64_t r = 1, e = p - 2;
    a %= p;
    while (e) {
        if (e & 1) r = (r * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return (uint32_t)r;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int nv, ngb, nF, nsets = 1;
    uint32_t p;
    if (!(cin >> nv >> p >> ngb >> nF >> nsets)) return 0;

    vector<Poly> G(ngb);
    for (int i = 0; i < ngb; ++i) {
        int nt; cin >> nt;
        G[i].resize(nt);
        for (int t = 0; t < nt; ++t) {
            Mon m{};
            for (int v = 0; v < nv; ++v) {
                int ev; cin >> ev;
                m.e[v] = (uint8_t)ev;
                m.deg += (uint16_t)ev;
            }
            int64_t cc; cin >> cc;
            cc %= (int64_t)p;
            if (cc < 0) cc += p;
            G[i][t] = {m, (uint32_t)cc};
        }
        sort(G[i].begin(), G[i].end(), [&](const Term& a, const Term& b) {
            return mon_gt(a.m, b.m, nv);
        });
        uint32_t inv = mod_inv(G[i][0].c, p);
        for (auto& t : G[i]) t.c = (uint32_t)(((uint64_t)t.c * inv) % p);
    }

    // Read nsets * nF quadrics and build Jacobian J_sets[s][nF][nv][nv]
    vector<vector<vector<vector<uint32_t>>>> J_sets(
        nsets, vector<vector<vector<uint32_t>>>(nF, vector<vector<uint32_t>>(nv, vector<uint32_t>(nv, 0)))
    );
    for (int s = 0; s < nsets; ++s) {
        for (int r = 0; r < nF; ++r) {
            int nt; cin >> nt;
            for (int t = 0; t < nt; ++t) {
                int e[MAXV]{};
                for (int v = 0; v < nv; ++v) cin >> e[v];
                int64_t cc; cin >> cc;
                cc %= (int64_t)p;
                if (cc < 0) cc += p;
                for (int c = 0; c < nv; ++c) {
                    if (e[c] > 0) {
                        int rem_v = -1;
                        for (int v = 0; v < nv; ++v) {
                            int ev = e[v] - (v == c ? 1 : 0);
                            if (ev > 0) rem_v = v;
                        }
                        if (rem_v >= 0) {
                            uint64_t val = ((uint64_t)e[c] * (uint64_t)cc) % p;
                            J_sets[s][r][c][rem_v] = (uint32_t)((J_sets[s][r][c][rem_v] + val) % p);
                        }
                    }
                }
            }
        }
    }

    // Build Std_d for d = 0 .. nF
    vector<vector<Mon>> Std(nF + 1);
    vector<unordered_map<Mon, int, MonHash>> StdIdx(nF + 1);
    Mon one{};
    Std[0].push_back(one);
    StdIdx[0][one] = 0;

    auto is_div_G = [&](const Mon& m) -> bool {
        for (const auto& g : G) {
            if (mon_divides(g[0].m, m, nv)) return true;
        }
        return false;
    };

    for (int d = 0; d < nF; ++d) {
        for (const auto& m : Std[d]) {
            for (int v = 0; v < nv; ++v) {
                Mon nm = m;
                nm.e[v]++;
                nm.deg++;
                if (StdIdx[d + 1].count(nm)) continue;
                if (!is_div_G(nm)) {
                    int idx = (int)Std[d + 1].size();
                    Std[d + 1].push_back(nm);
                    StdIdx[d + 1][nm] = idx;
                }
            }
        }
    }

    auto t_start = chrono::steady_clock::now();
    // Build mul_table[d][v][idx_m] -> vector<pair<idx_in_Std[d+1], coeff>>
    // Use priority_queue or sorted map reduction mod G
    struct CmpMon {
        int nv;
        bool operator()(const Mon& a, const Mon& b) const { return mon_gt(a, b, nv); }
    };

    vector<vector<vector<vector<pair<int, uint32_t>>>>> mul_table(
        nF, vector<vector<vector<pair<int, uint32_t>>>>(nv)
    );

    for (int d = 0; d < nF; ++d) {
        int sz = (int)Std[d].size();
        for (int v = 0; v < nv; ++v) {
            mul_table[d][v].resize(sz);
            for (int i = 0; i < sz; ++i) {
                Mon target = Std[d][i];
                target.e[v]++;
                target.deg++;
                auto it_std = StdIdx[d + 1].find(target);
                if (it_std != StdIdx[d + 1].end()) {
                    mul_table[d][v][i].push_back({it_std->second, 1});
                    continue;
                }
                // Top-reduce target mod G
                map<Mon, uint32_t, CmpMon> cur(CmpMon{nv});
                cur[target] = 1;
                vector<pair<int, uint32_t>> res;
                while (!cur.empty()) {
                    auto it = cur.begin();
                    Mon lm = it->first;
                    uint32_t lc = it->second;
                    cur.erase(it);
                    if (lc == 0) continue;
                    const Poly* red_g = nullptr;
                    for (const auto& g : G) {
                        if (mon_divides(g[0].m, lm, nv)) { red_g = &g; break; }
                    }
                    if (!red_g) {
                        int sidx = StdIdx[d + 1][lm];
                        res.push_back({sidx, lc});
                    } else {
                        Mon qm = mon_div(lm, (*red_g)[0].m, nv);
                        for (size_t k = 1; k < red_g->size(); ++k) {
                            Mon tm = mon_mul(qm, (*red_g)[k].m, nv);
                            uint32_t sub = (uint32_t)(((uint64_t)lc * (*red_g)[k].c) % p);
                            uint32_t& ref = cur[tm];
                            ref = (ref >= sub) ? (ref - sub) : (ref + p - sub);
                        }
                    }
                }
                mul_table[d][v][i] = std::move(res);
            }
        }
    }

    auto t_mul_done = chrono::steady_clock::now();
    cerr << "mul_table built in " << chrono::duration<double>(t_mul_done - t_start).count() << "s\n";

    vector<int> masks_by_k[MAXV + 1];
    for (int mask = 0; mask < (1 << nv); ++mask) {
        int k = __builtin_popcount(mask);
        if (k <= nF) masks_by_k[k].push_back(mask);
    }

    vector<vector<uint32_t>> dp(1 << nv);
    vector<vector<uint64_t>> next_acc(1 << nv);
    dp[0] = {1};

    for (int s = 0; s < nsets; ++s) {
        auto ts0 = chrono::steady_clock::now();
        const auto& J = J_sets[s];
        vector<vector<vector<vector<uint32_t>>>> J_mat(
            nF, vector<vector<vector<uint32_t>>>(nv)
        );
        for (int k = 0; k < nF; ++k) {
            int s0 = (int)Std[k].size();
            int s1 = (int)Std[k + 1].size();
            vector<uint64_t> tmp(s1);
            for (int c = 0; c < nv; ++c) {
                J_mat[k][c].assign(s0, vector<uint32_t>(s1, 0));
                for (int idx = 0; idx < s0; ++idx) {
                    fill(tmp.begin(), tmp.end(), 0);
                    for (int v = 0; v < nv; ++v) {
                        uint64_t jc = J[k][c][v];
                        if (jc == 0) continue;
                        for (const auto& pr : mul_table[k][v][idx]) {
                            tmp[pr.first] += jc * pr.second;
                        }
                    }
                    uint32_t* dst = J_mat[k][c][idx].data();
                    for (int j = 0; j < s1; ++j) dst[j] = (uint32_t)(tmp[j] % p);
                }
            }
        }
        auto ts1 = chrono::steady_clock::now();
        cerr << "Set " << s << " J_mat built in " << chrono::duration<double>(ts1 - ts0).count() << "s\n";

        for (int mask : masks_by_k[0]) dp[mask].clear();
        dp[0] = {1};
        for (int k = 0; k < nF; ++k) {
            int s0 = (int)Std[k].size();
            int s1 = (int)Std[k + 1].size();
            for (int nmask : masks_by_k[k + 1]) next_acc[nmask].assign(s1, 0);
            for (int mask : masks_by_k[k]) {
                const auto& vec = dp[mask];
                if (vec.empty()) continue;
                bool all_zero = true;
                for (uint32_t x : vec) if (x) { all_zero = false; break; }
                if (all_zero) continue;

                for (int c = 0; c < nv; ++c) {
                    if ((mask >> c) & 1) continue;
                    int nmask = mask | (1 << c);
                    uint64_t* __restrict__ dst = next_acc[nmask].data();
                    int higher = __builtin_popcount(mask >> (c + 1));
                    bool neg = (higher & 1) != 0;
                    const auto& mat = J_mat[k][c];

                    for (int idx = 0; idx < s0; ++idx) {
                        uint32_t vi = vec[idx];
                        if (vi == 0) continue;
                        uint64_t mult = neg ? (p - vi) : vi;
                        const uint32_t* __restrict__ row = mat[idx].data();
                        for (int j = 0; j < s1; ++j) {
                            dst[j] += mult * row[j];
                        }
                    }
                }
            }
            for (int mask : masks_by_k[k]) vector<uint32_t>().swap(dp[mask]);
            for (int nmask : masks_by_k[k + 1]) {
                dp[nmask].resize(s1);
                const uint64_t* src = next_acc[nmask].data();
                uint32_t* dst = dp[nmask].data();
                for (int i = 0; i < s1; ++i) dst[i] = (uint32_t)(src[i] % p);
                vector<uint64_t>().swap(next_acc[nmask]);
            }
        }
        auto ts2 = chrono::steady_clock::now();
        cerr << "Set " << s << " DP done in " << chrono::duration<double>(ts2 - ts1).count() << "s\n";

        int nonzero_minors = 0;
        for (int mask : masks_by_k[nF]) {
            const auto& vec = dp[mask];
            vector<pair<int, uint32_t>> terms;
            for (int i = 0; i < (int)vec.size(); ++i) {
                if (vec[i] != 0) terms.push_back({i, vec[i]});
            }
            vector<uint32_t>().swap(dp[mask]);
            if (terms.empty()) continue;
            nonzero_minors++;
            cout << "MINOR " << s << " " << terms.size();
            for (const auto& pr : terms) {
                const Mon& m = Std[nF][pr.first];
                for (int v = 0; v < nv; ++v) cout << " " << (int)m.e[v];
                cout << " " << pr.second;
            }
            cout << "\n";
        }
        cerr << "Set " << s << " nonzero_minors=" << nonzero_minors << "\n";
    }
    return 0;
}
