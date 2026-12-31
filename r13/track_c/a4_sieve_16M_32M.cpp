#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

static inline int chi5(int x) {
    int r = x % 5;
    if (r == 0) return 0;
    return (r == 1 || r == 4) ? 1 : -1;
}

struct Entry {
    int s2;
    int64_t r_a4;
    int64_t pred_tuples;
    bool mod50_empty;
};

int main() {
    const int s2_lo = 16000002;
    const int s2_hi = 32000000;
    const int N = s2_hi / 2;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> ea(N + 1, 0), eb(N + 1, 0);
    for (int d = 1; d <= N; ++d) {
        int cd = chi5(d);
        if (cd != 0) {
            for (int m = d; m <= N; m += d) ea[m] += (int64_t)d * cd;
        }
        int max_q = N / d;
        for (int q = 1; q <= max_q; ++q) {
            int cq = chi5(q);
            if (cq != 0) eb[d * q] += (int64_t)d * cq;
        }
    }

    std::vector<Entry> raw_cands;
    std::vector<Entry> viable_cands;
    raw_cands.reserve((s2_hi - s2_lo) / 2 + 1);
    viable_cands.reserve((s2_hi - s2_lo) / 2 + 1);

    int filtered_mod50_cnt = 0;
    for (int s2 = s2_lo; s2 <= s2_hi; s2 += 2) {
        int n = s2 / 2;
        int64_t r_a4 = 25 * eb[n] - 5 * ea[n];
        int64_t pred = r_a4 / 120;
        bool empty50 = (s2 % 50 == 10 || s2 % 50 == 40);
        Entry e{s2, r_a4, pred, empty50};
        raw_cands.push_back(e);
        if (empty50) {
            ++filtered_mod50_cnt;
        } else {
            viable_cands.push_back(e);
        }
    }

    auto cmp = [](const Entry& a, const Entry& b) {
        if (a.r_a4 != b.r_a4) return a.r_a4 > b.r_a4;
        return a.s2 > b.s2;
    };
    std::sort(raw_cands.begin(), raw_cands.end(), cmp);
    std::sort(viable_cands.begin(), viable_cands.end(), cmp);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::ofstream txt("r13/track_c/top10_16M_32M_viable.txt");
    std::ofstream txt_sorted("r13/track_c/top10_16M_32M_viable_s2sorted.txt");
    std::ofstream json("r13/track_c/top10_16M_32M_ranking.json");
    json << "{\n  \"s2_lo\": " << s2_lo
         << ",\n  \"s2_hi\": " << s2_hi
         << ",\n  \"even_total\": " << raw_cands.size()
         << ",\n  \"filtered_mod50_10_40\": " << filtered_mod50_cnt
         << ",\n  \"viable_total\": " << viable_cands.size()
         << ",\n  \"sieve_time_sec\": " << dt
         << ",\n  \"raw_top10\": [\n";
    for (int i = 0; i < 10; ++i) {
        json << (i ? ",\n" : "") << "    {\"rank\": " << (i + 1)
             << ", \"s2\": " << raw_cands[i].s2
             << ", \"s2_mod_50\": " << (raw_cands[i].s2 % 50)
             << ", \"mod50_empty\": " << (raw_cands[i].mod50_empty ? "true" : "false")
             << ", \"r_a4\": " << raw_cands[i].r_a4
             << ", \"pred_tuples\": " << raw_cands[i].pred_tuples << "}";
    }
    json << "\n  ],\n  \"viable_top10\": [\n";
    std::vector<int> top10_s2;
    top10_s2.reserve(10);
    for (int i = 0; i < 10; ++i) {
        txt << viable_cands[i].s2 << "\n";
        top10_s2.push_back(viable_cands[i].s2);
        json << (i ? ",\n" : "") << "    {\"rank\": " << (i + 1)
             << ", \"s2\": " << viable_cands[i].s2
             << ", \"s2_mod_50\": " << (viable_cands[i].s2 % 50)
             << ", \"r_a4\": " << viable_cands[i].r_a4
             << ", \"pred_tuples\": " << viable_cands[i].pred_tuples << "}";
    }
    json << "\n  ]\n}\n";

    std::sort(top10_s2.begin(), top10_s2.end());
    for (int s2 : top10_s2) txt_sorted << s2 << "\n";

    std::cout << "Sieved [" << s2_lo << ", " << s2_hi << "] (" << raw_cands.size()
              << " even, " << filtered_mod50_cnt << " mod50 empty, " << viable_cands.size()
              << " viable) in " << dt << "s.\n";
    std::cout << "Raw Top-10:\n";
    for (int i = 0; i < 10; ++i) {
        std::cout << "  #" << (i + 1) << " S2=" << raw_cands[i].s2
                  << " (mod50=" << (raw_cands[i].s2 % 50) << ")"
                  << " r_A4=" << raw_cands[i].r_a4
                  << " pred_tuples=" << raw_cands[i].pred_tuples << "\n";
    }
    std::cout << "Viable Top-10:\n";
    for (int i = 0; i < 10; ++i) {
        std::cout << "  #" << (i + 1) << " S2=" << viable_cands[i].s2
                  << " (mod50=" << (viable_cands[i].s2 % 50) << ")"
                  << " r_A4=" << viable_cands[i].r_a4
                  << " pred_tuples=" << viable_cands[i].pred_tuples << "\n";
    }
    return 0;
}
