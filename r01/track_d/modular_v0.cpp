// Track D Mission 3: Exhaustive modular solver for V0 (general 5x5 S1=0 bimagic squares) mod m.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

struct Tuple5 {
    uint8_t a[5];
};

static inline int mod_norm(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

struct SolverModM {
    int m;
    int s2;
    std::vector<int> primes;

    std::vector<std::vector<std::array<uint8_t, 4>>> by_c2;
    std::vector<std::vector<std::array<uint8_t, 3>>> by_04;
    std::vector<std::vector<std::array<uint8_t, 3>>> by_02;
    std::vector<std::vector<std::pair<uint8_t, uint8_t>>> pair_table;
    std::vector<Tuple5> all_tuples;

    bool found_any = false;
    bool found_prim = false;
    uint64_t sols_checked = 0;
    uint64_t step_count = 0;
    uint64_t max_steps = 0;
    bool timed_out = false;
    uint8_t witness[25]{};

    SolverModM(int m_, int s2_) : m(m_), s2(s2_) {
        int tmp = m;
        for (int p : {2, 3, 5}) {
            if (tmp % p == 0) {
                primes.push_back(p);
                while (tmp % p == 0) tmp /= p;
            }
        }
        by_c2.resize(m);
        by_04.resize(m * m);
        by_02.resize(m * m);
        pair_table.resize(m * m);

        for (int u = 0; u < m; ++u) {
            for (int v = 0; v < m; ++v) {
                int s = (u + v) % m;
                int q = (u * u + v * v) % m;
                pair_table[s * m + q].push_back({(uint8_t)u, (uint8_t)v});
            }
        }

        for (int x0 = 0; x0 < m; ++x0) {
            for (int x1 = 0; x1 < m; ++x1) {
                for (int x2 = 0; x2 < m; ++x2) {
                    int s123 = (x0 + x1 + x2) % m;
                    int q123 = (x0 * x0 + x1 * x1 + x2 * x2) % m;
                    int req_s = mod_norm(-s123, m);
                    int req_q = mod_norm(s2 - q123, m);
                    for (auto [x3, x4] : pair_table[req_s * m + req_q]) {
                        Tuple5 t{{(uint8_t)x0, (uint8_t)x1, (uint8_t)x2, x3, x4}};
                        all_tuples.push_back(t);
                        by_c2[x2].push_back({(uint8_t)x0, (uint8_t)x1, x3, x4});
                        by_04[x0 * m + x4].push_back({(uint8_t)x1, (uint8_t)x2, x3});
                        by_02[x0 * m + x2].push_back({(uint8_t)x1, x3, x4});
                    }
                }
            }
        }

        std::mt19937 rng(123456 + m * 31 + s2);
        auto tuple_score = [&](const Tuple5& t) {
            int sc = 0;
            for (int p : primes) {
                for (int i = 0; i < 5; ++i) {
                    if (t.a[i] % p != 0) { sc += 1; break; }
                }
            }
            return sc;
        };
        std::shuffle(all_tuples.begin(), all_tuples.end(), rng);
        std::stable_sort(all_tuples.begin(), all_tuples.end(), [&](const Tuple5& A, const Tuple5& B) {
            return tuple_score(A) > tuple_score(B);
        });
        for (auto& vec : by_c2) std::shuffle(vec.begin(), vec.end(), rng);
        for (auto& vec : by_04) std::shuffle(vec.begin(), vec.end(), rng);
        for (auto& vec : by_02) std::shuffle(vec.begin(), vec.end(), rng);
    }

    bool is_primitive(const uint8_t g[25]) const {
        for (int p : primes) {
            bool all_div = true;
            for (int i = 0; i < 25; ++i) {
                if (g[i] % p != 0) {
                    all_div = false;
                    break;
                }
            }
            if (all_div) return false;
        }
        return true;
    }

    void solve(bool stop_on_prim = true, uint64_t step_budget = 0) {
        max_steps = step_budget;
        step_count = 0;
        timed_out = false;
        uint8_t g[25]{};
        for (const auto& d0 : all_tuples) {
            g[0] = d0.a[0];
            g[6] = d0.a[1];
            g[12] = d0.a[2];
            g[18] = d0.a[3];
            g[24] = d0.a[4];

            for (const auto& d1 : by_c2[g[12]]) {
                g[4] = d1[0];
                g[8] = d1[1];
                g[16] = d1[2];
                g[20] = d1[3];

                for (const auto& r0 : by_04[g[0] * m + g[4]]) {
                    g[1] = r0[0];
                    g[2] = r0[1];
                    g[3] = r0[2];

                    for (const auto& c2 : by_02[g[2] * m + g[12]]) {
                        g[7] = c2[0];
                        g[17] = c2[1];
                        g[22] = c2[2];

                        for (const auto& r2 : by_c2[g[12]]) {
                            if (max_steps && ++step_count > max_steps) { timed_out = true; return; }
                            g[10] = r2[0];
                            g[11] = r2[1];
                            g[13] = r2[2];
                            g[14] = r2[3];

                            int s_c0 = (g[0] + g[10] + g[20]) % m;
                            int q_c0 = (g[0] * g[0] + g[10] * g[10] + g[20] * g[20]) % m;
                            int req_s_c0 = mod_norm(-s_c0, m);
                            int req_q_c0 = mod_norm(s2 - q_c0, m);

                            for (auto [x10, x30] : pair_table[req_s_c0 * m + req_q_c0]) {
                                g[5] = x10;
                                g[15] = x30;

                                int x41 = mod_norm(-(g[1] + g[6] + g[11] + g[16]), m);
                                int qc1 = (g[1] * g[1] + g[6] * g[6] + g[11] * g[11] + g[16] * g[16] + x41 * x41) % m;
                                if (qc1 != s2) continue;
                                g[21] = (uint8_t)x41;

                                int x14 = mod_norm(-(g[5] + g[6] + g[7] + g[8]), m);
                                int qr1 = (g[5] * g[5] + g[6] * g[6] + g[7] * g[7] + g[8] * g[8] + x14 * x14) % m;
                                if (qr1 != s2) continue;
                                g[9] = (uint8_t)x14;

                                int x34 = mod_norm(-(g[15] + g[16] + g[17] + g[18]), m);
                                int qr3 = (g[15] * g[15] + g[16] * g[16] + g[17] * g[17] + g[18] * g[18] + x34 * x34) % m;
                                if (qr3 != s2) continue;
                                g[19] = (uint8_t)x34;

                                if ((g[4] + g[9] + g[14] + g[19] + g[24]) % m != 0) continue;
                                int qc4 = (g[4] * g[4] + g[9] * g[9] + g[14] * g[14] + g[19] * g[19] + g[24] * g[24]) % m;
                                if (qc4 != s2) continue;

                                int x43 = mod_norm(-(g[20] + g[21] + g[22] + g[24]), m);
                                int qr4 = (g[20] * g[20] + g[21] * g[21] + g[22] * g[22] + x43 * x43 + g[24] * g[24]) % m;
                                if (qr4 != s2) continue;
                                g[23] = (uint8_t)x43;

                                if ((g[3] + g[8] + g[13] + g[18] + g[23]) % m != 0) continue;
                                int qc3 = (g[3] * g[3] + g[8] * g[8] + g[13] * g[13] + g[18] * g[18] + g[23] * g[23]) % m;
                                if (qc3 != s2) continue;

                                found_any = true;
                                ++sols_checked;
                                if (is_primitive(g)) {
                                    found_prim = true;
                                    for (int i = 0; i < 25; ++i) witness[i] = g[i];
                                    if (stop_on_prim) return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

int main(int argc, char** argv) {
    std::vector<int> mods = {2, 3, 4, 5, 8, 9, 16, 25, 27};
    if (argc > 1) {
        mods.clear();
        for (int i = 1; i < argc; ++i) mods.push_back(std::atoi(argv[i]));
    }

    for (int m : mods) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> all_s2, prim_s2;
        std::vector<int> sq_units;
        for (int c = 1; c < m; ++c) {
            if (std::gcd(c, m) == 1) sq_units.push_back((c * c) % m);
        }
        std::sort(sq_units.begin(), sq_units.end());
        sq_units.erase(std::unique(sq_units.begin(), sq_units.end()), sq_units.end());

        std::vector<int> visited(m, 0);
        std::vector<int> ans_any(m, 0), ans_prim(m, 0);

        for (int s2 = 0; s2 < m; ++s2) {
            if (visited[s2]) continue;
            if (m % 2 == 0 && (s2 % 2) != 0) {
                for (int u : sq_units) visited[(s2 * u) % m] = 1;
                continue;
            }
            SolverModM solver(m, s2);
            solver.solve(true, 10000000ULL);
            if (solver.timed_out) {
                std::cout << "  [UNRESOLVED m=" << m << " s2=" << s2 << " after 10M steps; found_any=" << solver.found_any << "]" << std::endl;
            }
            for (int u : sq_units) {
                int s2_orb = (s2 * u) % m;
                visited[s2_orb] = 1;
                ans_any[s2_orb] = solver.found_any ? 1 : 0;
                ans_prim[s2_orb] = solver.found_prim ? 1 : 0;
            }
        }

        for (int s2 = 0; s2 < m; ++s2) {
            if (ans_any[s2]) all_s2.push_back(s2);
            if (ans_prim[s2]) prim_s2.push_back(s2);
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "m=" << m << " (" << dt << "s): all_S2=[";
        for (size_t i = 0; i < all_s2.size(); ++i) std::cout << (i ? "," : "") << all_s2[i];
        std::cout << "] prim_S2=[";
        for (size_t i = 0; i < prim_s2.size(); ++i) std::cout << (i ? "," : "") << prim_s2[i];
        std::cout << "]" << std::endl;
    }
    return 0;
}
