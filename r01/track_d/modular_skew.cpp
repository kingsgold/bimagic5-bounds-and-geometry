// Track D Mission 3: Exhaustive modular solver for V_skew mod m in {2,3,4,5,8,9,16,25,27}.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>

static inline int mod_norm(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

int mod_inv(int a, int m) {
    int t = 0, newt = 1, r = m, newr = a % m;
    while (newr != 0) {
        int q = r / newr;
        int tt = t - q * newt; t = newt; newt = tt;
        int rr = r - q * newr; r = newr; newr = rr;
    }
    return t < 0 ? t + m : t;
}

int main() {
    std::vector<int> mods = {2, 3, 4, 5, 8, 9, 16, 25, 27};
    for (int m : mods) {
        auto t0 = std::chrono::steady_clock::now();
        bool is_even = (m % 2 == 0);
        int M = is_even ? 2 * m : m;
        int m_half = is_even ? m / 2 : m;
        int inv2 = is_even ? 0 : mod_inv(2, M);

        std::vector<int> primes;
        int tmp = m;
        for (int p : {2, 3, 5}) {
            if (tmp % p == 0) {
                primes.push_back(p);
                while (tmp % p == 0) tmp /= p;
            }
        }

        std::vector<std::vector<std::pair<int, int>>> pairs_by_h(m_half);
        for (int x = 0; x < M; ++x) {
            for (int y = 0; y < M; ++y) {
                int h = (x * x + y * y) % m_half;
                pairs_by_h[h].push_back({x, y});
            }
        }

        std::vector<int> all_s2, prim_s2;

        for (int h = 0; h < m_half; ++h) {
            int s2_mod_m = (2 * h) % m;
            const auto& pts = pairs_by_h[h];
            if (pts.empty()) continue;

            // Bucket (c, d) by key = (p1 << 1 | p2) * m + ((c2^2 - c1^2 + d2^2 - d1^2) mod m)
            struct CD { int c1, c2, d1, d2; };
            std::vector<std::vector<CD>> buckets(4 * m);
            for (auto [c1, c2] : pts) {
                for (auto [d1, d2] : pts) {
                    int p1 = is_even ? ((c1 + d1 + c2 - d2) & 1) : 0;
                    int p2 = is_even ? ((c1 - d1 + c2 + d2) & 1) : 0;
                    int diff = mod_norm(c2 * c2 - c1 * c1 + d2 * d2 - d1 * d1, m);
                    buckets[((p1 << 1) | p2) * m + diff].push_back({c1, c2, d1, d2});
                }
            }

            bool found_any = false, found_prim = false;
            for (auto [a1, a2] : pts) {
                if (found_prim) break;
                for (auto [b1, b2] : pts) {
                    if (found_prim) break;
                    int p1 = is_even ? ((b1 + a2) & 1) : 0;
                    int p2 = is_even ? ((a1 + b2) & 1) : 0;
                    int diff = mod_norm(a1 * a1 - b2 * b2, m);
                    const auto& bkt = buckets[((p1 << 1) | p2) * m + diff];
                    for (const auto& cd : bkt) {
                        int c1 = cd.c1, c2 = cd.c2, d1 = cd.d1, d2 = cd.d2;
                        int num0 = -(b1 + c1 + d1 + a2 + c2 - d2);
                        int num1 = -(b1 + c1 + d1 - a2 - c2 + d2);
                        int num2 = -(a1 + c1 - d1 + b2 + c2 + d2);
                        int num3 =  (a1 + c1 - d1 - b2 - c2 - d2);
                        int u0, u1, u2, u3;
                        if (is_even) {
                            u0 = mod_norm(num0 / 2, m);
                            u1 = mod_norm(num1 / 2, m);
                            u2 = mod_norm(num2 / 2, m);
                            u3 = mod_norm(num3 / 2, m);
                        } else {
                            u0 = mod_norm(num0 * inv2, m);
                            u1 = mod_norm(num1 * inv2, m);
                            u2 = mod_norm(num2 * inv2, m);
                            u3 = mod_norm(num3 * inv2, m);
                        }
                        if ((c1*c1 + u0*u0 + b1*b1 + u1*u1 + d1*d1) % m != s2_mod_m) continue;
                        if ((u2*u2 + c2*c2 + b2*b2 + d2*d2 + u3*u3) % m != s2_mod_m) continue;
                        if ((c1*c1 + u2*u2 + a1*a1 + u3*u3 + d1*d1) % m != s2_mod_m) continue;
                        if ((u0*u0 + c2*c2 + a2*a2 + d2*d2 + u1*u1) % m != s2_mod_m) continue;
                        found_any = true;
                        int entries[12] = {a1,a2,b1,b2,c1,c2,d1,d2,u0,u1,u2,u3};
                        bool prim = true;
                        for (int p : primes) {
                            bool all0 = true;
                            for (int e : entries) if (e % p != 0) { all0 = false; break; }
                            if (all0) { prim = false; break; }
                        }
                        if (prim) { found_prim = true; break; }
                    }
                }
            }
            if (found_any) all_s2.push_back(s2_mod_m);
            if (found_prim) prim_s2.push_back(s2_mod_m);
        }
        std::sort(all_s2.begin(), all_s2.end());
        std::sort(prim_s2.begin(), prim_s2.end());
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "skew m=" << m << " (" << dt << "s): all_S2=[";
        for (size_t i = 0; i < all_s2.size(); ++i) std::cout << (i ? "," : "") << all_s2[i];
        std::cout << "] prim_S2=[";
        for (size_t i = 0; i < prim_s2.size(); ++i) std::cout << (i ? "," : "") << prim_s2[i];
        std::cout << "]" << std::endl;
    }
    return 0;
}
