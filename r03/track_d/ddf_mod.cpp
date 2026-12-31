// Fast exact C++20 distinct-degree factorization (DDF) over F_p.
#include <cstdint>
#include <iostream>
#include <vector>

using Poly = std::vector<uint32_t>;

static uint32_t mod_pow(uint64_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1;
    a %= p;
    while (e) {
        if (e & 1) r = (r * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return (uint32_t)r;
}

static void trim(Poly& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

static Poly poly_mod(Poly a, const Poly& b, uint32_t p) {
    trim(a);
    if (a.size() < b.size()) return a;
    uint32_t inv = mod_pow(b.back(), p - 2, p);
    for (int k = (int)a.size() - (int)b.size(); k >= 0; --k) {
        uint32_t c = a[k + b.size() - 1];
        if (c == 0) continue;
        uint64_t f = ((uint64_t)c * inv) % p;
        for (size_t j = 0; j < b.size(); ++j) {
            uint64_t sub = (f * b[j]) % p;
            a[k + j] = (a[k + j] >= sub) ? (uint32_t)(a[k + j] - sub) : (uint32_t)(a[k + j] + p - sub);
        }
    }
    trim(a);
    return a;
}

static Poly poly_div(Poly a, const Poly& b, uint32_t p) {
    trim(a);
    if (a.size() < b.size()) return {};
    Poly q(a.size() - b.size() + 1, 0);
    uint32_t inv = mod_pow(b.back(), p - 2, p);
    for (int k = (int)a.size() - (int)b.size(); k >= 0; --k) {
        uint32_t c = a[k + b.size() - 1];
        if (c == 0) continue;
        uint64_t f = ((uint64_t)c * inv) % p;
        q[k] = (uint32_t)f;
        for (size_t j = 0; j < b.size(); ++j) {
            uint64_t sub = (f * b[j]) % p;
            a[k + j] = (a[k + j] >= sub) ? (uint32_t)(a[k + j] - sub) : (uint32_t)(a[k + j] + p - sub);
        }
    }
    trim(q);
    return q;
}

static Poly poly_mul_mod(const Poly& a, const Poly& b, const Poly& m, uint32_t p) {
    if (a.empty() || b.empty()) return {};
    std::vector<uint64_t> tmp(a.size() + b.size() - 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i]) continue;
        for (size_t j = 0; j < b.size(); ++j) {
            tmp[i + j] += (uint64_t)a[i] * b[j];
            if (tmp[i + j] >= (1ULL << 61)) tmp[i + j] %= p;
        }
    }
    Poly r(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) r[i] = (uint32_t)(tmp[i] % p);
    return poly_mod(std::move(r), m, p);
}

static Poly poly_gcd(Poly a, Poly b, uint32_t p) {
    trim(a); trim(b);
    while (!b.empty()) {
        Poly r = poly_mod(std::move(a), b, p);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        uint32_t inv = mod_pow(a.back(), p - 2, p);
        for (auto& x : a) x = (uint32_t)(((uint64_t)x * inv) % p);
    }
    return a;
}

static Poly poly_powmod(Poly base, uint64_t e, const Poly& m, uint32_t p) {
    Poly res = {1};
    Poly cur = poly_mod(std::move(base), m, p);
    while (e) {
        if (e & 1) res = poly_mul_mod(res, cur, m, p);
        e >>= 1;
        if (e) cur = poly_mul_mod(cur, cur, m, p);
    }
    return res;
}

int main() {
    uint32_t p;
    int deg;
    while (std::cin >> p >> deg) {
        Poly f(deg + 1);
        for (int i = 0; i <= deg; ++i) std::cin >> f[i];
        trim(f);
        Poly df;
        for (size_t i = 1; i < f.size(); ++i) df.push_back((uint32_t)(((uint64_t)i * f[i]) % p));
        Poly g = poly_gcd(f, df, p);
        int gdeg = (int)g.size() - 1;
        std::cout << "DEG " << (int)f.size() - 1 << " SQF_GCD_DEG " << (gdeg < 0 ? 0 : gdeg) << "\n";
        Poly cur = (gdeg > 0) ? poly_div(f, g, p) : f;
        Poly h = {0, 1};
        int d = 1;
        std::cout << "DDF";
        while ((int)cur.size() - 1 >= 2 * d) {
            h = poly_powmod(h, p, cur, p);
            Poly hx = h;
            if (hx.size() < 2) hx.resize(2, 0);
            hx[1] = (hx[1] + p - 1) % p;
            Poly gd = poly_gcd(hx, cur, p);
            int gd_deg = (int)gd.size() - 1;
            if (gd_deg > 0) {
                std::cout << " " << d << ":" << (gd_deg / d);
                cur = poly_div(cur, gd, p);
                h = poly_mod(h, cur, p);
            }
            ++d;
        }
        if ((int)cur.size() - 1 > 0) {
            std::cout << " " << ((int)cur.size() - 1) << ":1";
        }
        std::cout << "\n";
    }
    return 0;
}
