#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using u128 = unsigned __int128;

static std::string to_str(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s.push_back(static_cast<char>('0' + static_cast<int>(v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

struct RowData {
    int n;
    int k;
    int M;
    u32 board_mask;
    u32 full_cols;
    u32 even_bits;
    std::vector<u32> masks;
    std::vector<u32> forbid;
    std::vector<u32> add_cols;
    std::vector<std::vector<u16>> compat;
};

static RowData init_rows(int n, int k) {
    RowData rd;
    rd.n = n;
    rd.k = k;
    rd.board_mask = (1u << n) - 1u;
    rd.full_cols = 0u;
    rd.even_bits = 0u;
    for (int c = 0; c < n; ++c) {
        rd.full_cols |= (static_cast<u32>(k) << (2 * c));
        rd.even_bits |= (1u << (2 * c));
    }

    auto gen = [&](auto&& self, int pos, int left, u32 m) -> void {
        if (left == 0) {
            rd.masks.push_back(m);
            return;
        }
        if (pos + 2 * (left - 1) >= n) return;
        self(self, pos + 2, left - 1, m | (1u << pos));
        self(self, pos + 1, left, m);
    };
    gen(gen, 0, k, 0u);

    rd.M = static_cast<int>(rd.masks.size());
    rd.forbid.resize(rd.M);
    rd.add_cols.resize(rd.M);
    rd.compat.resize(rd.M);

    for (int i = 0; i < rd.M; ++i) {
        u32 m = rd.masks[i];
        rd.forbid[i] = (m | (m << 1) | (m >> 1)) & rd.board_mask;
        u32 ac = 0u;
        for (int c = 0; c < n; ++c) {
            if ((m >> c) & 1u) ac |= (1u << (2 * c));
        }
        rd.add_cols[i] = ac;
    }

    for (int i = 0; i < rd.M; ++i) {
        for (int j = 0; j < rd.M; ++j) {
            if ((rd.masks[j] & rd.forbid[i]) == 0u) {
                rd.compat[i].push_back(static_cast<u16>(j));
            }
        }
    }
    return rd;
}

static inline bool is_feasible(u32 ncols, u32 m, u32 f, int rem, int n, int k) {
    // 1. Single-column feasibility
    const int max_even = (rem + 1) / 2;
    const int max_blk = rem / 2;
    for (int c = 0; c < n; ++c) {
        int col_c = static_cast<int>((ncols >> (2 * c)) & 3u);
        int need_c = k - col_c;
        int avail_max = ((f >> c) & 1u) ? max_blk : max_even;
        if (need_c > avail_max) return false;
    }
    // 2. Adjacent-pair feasibility (260x state reduction!)
    // ONLY subtract 1 if row r actually has a king in col c OR c+1.
    const int two_k = 2 * k;
    for (int c = 0; c < n - 1; ++c) {
        int col_c = static_cast<int>((ncols >> (2 * c)) & 3u);
        int col_n = static_cast<int>((ncols >> (2 * (c + 1))) & 3u);
        int need_pair = two_k - col_c - col_n;
        int avail_max = (((m >> c) & 3u) != 0u) ? max_blk : max_even;
        if (need_pair > avail_max) return false;
    }
    return true;
}

struct State {
    u32 cols;
    u32 ways;
};

struct Entry {
    u32 cols;
    u32 ways;
    u16 mask_idx;
};

struct Group {
    u32 cols;
    size_t start;
    size_t end;
};

static inline u32 get_at_max(u32 cols, int k, u32 even_bits) {
    if (k == 3) return (cols & (cols >> 1)) & even_bits;
    if (k == 2) return (cols >> 1) & even_bits;
    return cols & even_bits;
}

static void coalesce(std::vector<State>& out) {
    if (out.size() <= 1) return;
    std::sort(out.begin(), out.end(),
              [](const State& a, const State& b) { return a.cols < b.cols; });
    size_t w = 0;
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i].cols == out[w].cols) {
            if (out[w].ways > UINT32_MAX - out[i].ways) {
                std::cerr << "ERROR: u32 ways overflow!\n";
                std::exit(2);
            }
            out[w].ways += out[i].ways;
        } else {
            ++w;
            out[w] = out[i];
        }
    }
    out.resize(w + 1);
}

static std::vector<Entry> build_half(const RowData& rd, int H, int build_threads, bool verbose) {
    const int n = rd.n;
    const int k = rd.k;
    const int M = rd.M;

    std::vector<std::vector<State>> dp(M);
    for (int i = 0; i < M; ++i) {
        if (is_feasible(rd.add_cols[i], rd.masks[i], rd.forbid[i], n - 1, n, k)) {
            dp[i].push_back({rd.add_cols[i], 1u});
        }
    }

    for (int r = 2; r <= H; ++r) {
        auto tr0 = std::chrono::steady_clock::now();
        const int rem = n - r;
        std::vector<std::vector<State>> next_dp(M);

        // Cap threads in build_half to control transient vector RAM across threads
        #pragma omp parallel for schedule(dynamic) num_threads(build_threads)
        for (int mj = 0; mj < M; ++mj) {
            const u32 m = rd.masks[mj];
            const u32 f = rd.forbid[mj];
            const u32 ac = rd.add_cols[mj];
            auto& out = next_dp[mj];

            for (u16 mi : rd.compat[mj]) {
                const auto& src = dp[mi];
                for (const auto& kv : src) {
                    u32 cols = kv.cols;
                    if ((get_at_max(cols, k, rd.even_bits) & ac) != 0u) continue;
                    u32 ncols = cols + ac;
                    if (!is_feasible(ncols, m, f, rem, n, k)) continue;
                    out.push_back({ncols, kv.ways});
                }
                if (out.size() >= 1500000) {
                    coalesce(out);
                }
            }

            coalesce(out);
            out.shrink_to_fit();
        }

        dp.swap(next_dp);
        std::vector<std::vector<State>>().swap(next_dp);

        if (verbose) {
            size_t total_entries = 0;
            u32 max_ways = 0;
            for (const auto& v : dp) {
                total_entries += v.size();
                for (const auto& s : v) {
                    if (s.ways > max_ways) max_ways = s.ways;
                }
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
            std::cout << "  [half H=" << H << "] row " << r << "/" << H
                      << " | entries=" << total_entries
                      << " | max_ways=" << max_ways
                      << " | ram~" << std::fixed << std::setprecision(1)
                      << (total_entries * sizeof(State) / (1024.0 * 1024.0)) << " MB"
                      << " | " << std::setprecision(2) << sec << "s" << std::endl;
        }
    }

    size_t total = 0;
    for (const auto& v : dp) total += v.size();
    std::vector<Entry> flat;
    flat.reserve(total);
    for (int mi = 0; mi < M; ++mi) {
        for (const auto& kv : dp[mi]) {
            flat.push_back({kv.cols, kv.ways, static_cast<u16>(mi)});
        }
        std::vector<State>().swap(dp[mi]);
    }
    std::vector<std::vector<State>>().swap(dp);

    std::sort(flat.begin(), flat.end(),
              [](const Entry& a, const Entry& b) { return a.cols < b.cols; });
    return flat;
}

static std::vector<Group> build_groups(const std::vector<Entry>& entries) {
    std::vector<Group> groups;
    if (entries.empty()) return groups;
    size_t start = 0;
    u32 cur = entries[0].cols;
    for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i].cols != cur) {
            groups.push_back({cur, start, i});
            cur = entries[i].cols;
            start = i;
        }
    }
    groups.push_back({cur, start, entries.size()});
    return groups;
}

static u128 join_halves(const RowData& rd,
                        const std::vector<Entry>& top, const std::vector<Group>& g_top,
                        const std::vector<Entry>& bot, const std::vector<Group>& g_bot) {
    const int nthreads = omp_get_max_threads();
    std::vector<u128> thread_acc(nthreads, 0);

    const size_t G = g_top.size();
    #pragma omp parallel for schedule(dynamic, 256)
    for (long long gi = 0; gi < static_cast<long long>(G); ++gi) {
        const auto& gt = g_top[gi];
        const u32 comp = rd.full_cols - gt.cols;
        auto it = std::lower_bound(g_bot.begin(), g_bot.end(), comp,
                                   [](const Group& g, u32 val) { return g.cols < val; });
        if (it == g_bot.end() || it->cols != comp) continue;

        u128 local = 0;
        const size_t bs = it->start, be = it->end;
        for (size_t i = gt.start; i < gt.end; ++i) {
            const u32 m1 = rd.masks[top[i].mask_idx];
            const u128 w1 = top[i].ways;
            for (size_t j = bs; j < be; ++j) {
                if ((m1 & rd.forbid[bot[j].mask_idx]) == 0u) {
                    local += w1 * static_cast<u128>(bot[j].ways);
                }
            }
        }
        thread_acc[omp_get_thread_num()] += local;
    }

    u128 total = 0;
    for (u128 v : thread_acc) total += v;
    return total;
}

struct SolveResult {
    u128 ans;
    size_t top_entries;
    size_t bot_entries;
    size_t top_groups;
    size_t bot_groups;
    double elapsed_sec;
};

static SolveResult solve_case(int k, int n, int h1, int build_threads, bool verbose) {
    auto t0 = std::chrono::steady_clock::now();
    RowData rd = init_rows(n, k);
    int h2 = n - h1;

    if (verbose) {
        std::cout << "Solving k=" << k << " n=" << n << " (split " << h1 << "+" << h2
                  << ", valid_rows=" << rd.M
                  << ", build_threads=" << build_threads
                  << ", join_threads=" << omp_get_max_threads() << ")" << std::endl;
    }

    SolveResult res{};
    if (h1 == h2) {
        std::vector<Entry> top = build_half(rd, h1, build_threads, verbose);
        std::vector<Group> g_top = build_groups(top);
        res.top_entries = res.bot_entries = top.size();
        res.top_groups = res.bot_groups = g_top.size();
        auto tj = std::chrono::steady_clock::now();
        res.ans = join_halves(rd, top, g_top, top, g_top);
        if (verbose) {
            double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
            std::cout << "  [join] unique_cols=" << g_top.size() << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
        }
    } else if (h2 > h1) {
        // Build the deeper half FIRST on an empty heap so peak row 7 of both halves never overlap!
        std::vector<Entry> bot = build_half(rd, h2, build_threads, verbose);
        std::vector<Group> g_bot = build_groups(bot);
        std::vector<Entry> top = build_half(rd, h1, build_threads, verbose);
        std::vector<Group> g_top = build_groups(top);
        res.top_entries = top.size();
        res.bot_entries = bot.size();
        res.top_groups = g_top.size();
        res.bot_groups = g_bot.size();
        auto tj = std::chrono::steady_clock::now();
        res.ans = join_halves(rd, top, g_top, bot, g_bot);
        if (verbose) {
            double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
            std::cout << "  [join] top_cols=" << g_top.size() << " bot_cols=" << g_bot.size()
                      << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
        }
    } else {
        std::vector<Entry> top = build_half(rd, h1, build_threads, verbose);
        std::vector<Group> g_top = build_groups(top);
        std::vector<Entry> bot = build_half(rd, h2, build_threads, verbose);
        std::vector<Group> g_bot = build_groups(bot);
        res.top_entries = top.size();
        res.bot_entries = bot.size();
        res.top_groups = g_top.size();
        res.bot_groups = g_bot.size();
        auto tj = std::chrono::steady_clock::now();
        res.ans = join_halves(rd, top, g_top, bot, g_bot);
        if (verbose) {
            double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
            std::cout << "  [join] top_cols=" << g_top.size() << " bot_cols=" << g_bot.size()
                      << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
        }
    }

    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static bool run_verify(int build_threads) {
    bool all_ok = true;
    struct Test { int k; int n; int h1; const char* expected; };
    std::vector<Test> tests = {
        {2, 8,  4, "2"},
        {2, 9,  4, "664"},
        {2, 10, 5, "146510"},
        {2, 11, 5, "31197434"},
        {2, 12, 6, "6798881226"},
        {3, 12, 6, "2"},
        {3, 13, 6, "42732"},
        {3, 14, 7, "596777194"},
        {3, 14, 6, "596777194"},
        {3, 15, 7, "8095998115214"},
        {3, 15, 6, "8095998115214"},
    };
    std::cout << "=== VERIFYING KNOWN OEIS VALUES (A389766 & A389770) ===" << std::endl;
    for (const auto& tc : tests) {
        auto r = solve_case(tc.k, tc.n, tc.h1, build_threads, false);
        std::string got = to_str(r.ans);
        bool ok = (got == tc.expected);
        if (!ok) all_ok = false;
        std::cout << "k=" << tc.k << " n=" << std::setw(2) << tc.n
                  << " (" << tc.h1 << "+" << (tc.n - tc.h1) << ")"
                  << " | got=" << got
                  << " | match=" << (ok ? "PASS" : "FAIL")
                  << " | entries=(" << r.top_entries << "," << r.bot_entries << ")"
                  << " | " << std::fixed << std::setprecision(3) << r.elapsed_sec << "s"
                  << std::endl;
    }
    return all_ok;
}

int main(int argc, char** argv) {
    int default_build_threads = std::min(12, omp_get_max_threads());
    int build_threads = default_build_threads;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) {
            build_threads = std::max(1, std::stoi(argv[++i]));
        } else {
            pos.push_back(a);
        }
    }

    if (pos.size() == 1 && pos[0] == "--verify") {
        return run_verify(build_threads) ? 0 : 1;
    }
    if (pos.size() < 2) {
        std::cerr << "Usage: solver.exe <k> <n> [split_h1] [--threads N]  OR  solver.exe --verify\n";
        return 1;
    }
    int k = std::stoi(pos[0]);
    int n = std::stoi(pos[1]);
    int h1 = (pos.size() >= 3) ? std::stoi(pos[2]) : (n / 2);
    if (k < 1 || k > 3 || n < 4 || n > 16 || h1 < 1 || h1 >= n) {
        std::cerr << "Invalid parameters (k in 1..3, n in 4..16, 1 <= split_h1 < n)\n";
        return 1;
    }
    auto r = solve_case(k, n, h1, build_threads, true);
    std::cout << "RESULT k=" << k << " n=" << n << " (" << h1 << "+" << (n - h1) << ")"
              << " | a(n)=" << to_str(r.ans)
              << " | top_entries=" << r.top_entries << " (uniq=" << r.top_groups << ")"
              << " | bot_entries=" << r.bot_entries << " (uniq=" << r.bot_groups << ")"
              << " | time=" << std::fixed << std::setprecision(3) << r.elapsed_sec << "s"
              << std::endl;
    return 0;
}
