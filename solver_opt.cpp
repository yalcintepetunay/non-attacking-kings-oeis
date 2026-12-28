#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

static constexpr u64 OPT_CKPT_MAGIC = 0xA38709800F700001ULL;
static constexpr u64 HALF_CKPT_MAGIC = 0xA38709800F700002ULL;
static constexpr int NUM_JOIN_BUCKETS = 32;
static constexpr size_t PASS_BATCH_SIZE = 1000000;
static constexpr size_t IN_PASS_COALESCE = 200000;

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

static std::string join_path(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    char back = dir.back();
    if (back == '/' || back == '\\') return dir + file;
    return dir + "/" + file;
}

static bool file_exists(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return ifs.good();
}

static u64 file_size_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return 0;
    std::streamoff pos = ifs.tellg();
    return (pos > 0) ? static_cast<u64>(pos) : 0ULL;
}

static void replace_file(const std::string& tmp, const std::string& dst) {
    std::remove(dst.c_str());
    std::rename(tmp.c_str(), dst.c_str());
}

static u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline u64 rev_mask(u64 m, int n) {
    u64 r = 0;
    for (int i = 0; i < n; ++i) {
        r = (r << 1) | ((m >> i) & 1ULL);
    }
    return r;
}

static inline u128 rev_cols(u128 cols, int n) {
    u128 r = 0;
    for (int c = 0; c < n; ++c) {
        r = (r << 3) | ((cols >> (3 * c)) & u128(7));
    }
    return r;
}

// Compact 8-byte column vector for n <= 21 (3 bits/col)
struct Col64 {
    u64 lo;
    static Col64 from_u128(u128 v) { return {static_cast<u64>(v)}; }
    u128 val() const { return static_cast<u128>(lo); }
    bool operator<(const Col64& o) const { return lo < o.lo; }
    bool operator==(const Col64& o) const { return lo == o.lo; }
    bool operator!=(const Col64& o) const { return lo != o.lo; }
    u64 hash() const { return mix64(lo); }
};

// Compact 16-byte, 8-byte aligned column vector for 22 <= n <= 42 (3 bits/col)
struct Col128 {
    u64 lo;
    u64 hi;
    static Col128 from_u128(u128 v) {
        return {static_cast<u64>(v), static_cast<u64>(v >> 64)};
    }
    u128 val() const { return static_cast<u128>(lo) | (static_cast<u128>(hi) << 64); }
    bool operator<(const Col128& o) const {
        return (hi != o.hi) ? (hi < o.hi) : (lo < o.lo);
    }
    bool operator==(const Col128& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Col128& o) const { return !(*this == o); }
    u64 hash() const { return mix64(lo ^ mix64(hi)); }
};

template <typename ColT>
struct State {
    ColT cols;
    u64 ways;
};

template <typename ColT>
struct Entry {
    ColT cols;
    u64 ways;
    u32 mask_idx; // full mask index (0..M-1)
};

template <typename ColT>
struct Group {
    ColT cols;
    size_t start;
    size_t end;
};

struct Options {
    int build_threads = 10;
    size_t disk_threshold_mb = 700;
    double max_disk_gb = 18.0; // max size of single dp_cur file (cur+next <= 36 GB)
    int passes_override = 0;   // 0 = auto
    double max_seconds = 0.0;  // 0 = unlimited
    bool use_ckpt = true;
    std::string work_dir = "work";
    std::string checkpoint_dir = "checkpoints";
    std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
};

static double elapsed_since_start(const Options& opts) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - opts.start_time).count();
}

static inline int greedy_mis(u64 avail) {
    int cnt = 0;
    while (avail) {
        u64 lsb = avail & (~avail + 1ULL);
        ++cnt;
        avail &= ~(lsb | (lsb << 1));
    }
    return cnt;
}

template <typename ColT>
struct RowData {
    int n;
    int k;
    u32 M; // live full masks
    u32 C; // canonical masks (i <= rev_idx[i])
    u64 board_mask;
    u128 full_cols;
    u128 lane_low;

    // Full mask tables (0..M-1)
    std::vector<u64> masks;
    std::vector<u64> forbid;
    std::vector<u128> add_cols;
    std::vector<u32> rev_idx;
    std::vector<u32> full_to_canon;

    // Canonical tables (0..C-1)
    std::vector<u32> canon_to_full;
    std::vector<uint8_t> is_pal;
    // Push adjacency lists (sorted ascending by target cj)
    std::vector<std::vector<u32>> compat_direct;
    std::vector<std::vector<u32>> compat_mirror;
    // Pull adjacency lists (for fast in-RAM mode)
    std::vector<std::vector<u32>> pull_direct;
    std::vector<std::vector<u32>> pull_mirror;
};

template <typename ColT>
static RowData<ColT> init_rows(int n, int k, bool verbose) {
    auto t0 = std::chrono::steady_clock::now();
    RowData<ColT> rd;
    rd.n = n;
    rd.k = k;
    rd.board_mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    rd.full_cols = 0;
    rd.lane_low = 0;
    for (int c = 0; c < n; ++c) {
        rd.full_cols |= (static_cast<u128>(k) << (3 * c));
        rd.lane_low |= (static_cast<u128>(1) << (3 * c));
    }

    auto gen = [&](auto&& self, int pos, int left, u64 m) -> void {
        if (left == 0) {
            u64 f = (m | (m << 1) | (m >> 1)) & rd.board_mask;
            u64 avail = rd.board_mask ^ f;
            if (greedy_mis(avail) >= k) {
                rd.masks.push_back(m);
            }
            return;
        }
        if (pos + 2 * (left - 1) >= n) return;
        self(self, pos + 2, left - 1, m | (1ULL << pos));
        self(self, pos + 1, left, m);
    };
    gen(gen, 0, k, 0ULL);
    std::sort(rd.masks.begin(), rd.masks.end());

    rd.M = static_cast<u32>(rd.masks.size());
    rd.forbid.resize(rd.M);
    rd.add_cols.resize(rd.M);
    rd.rev_idx.resize(rd.M);
    rd.full_to_canon.resize(rd.M);

    for (u32 i = 0; i < rd.M; ++i) {
        u64 m = rd.masks[i];
        rd.forbid[i] = (m | (m << 1) | (m >> 1)) & rd.board_mask;
        u128 ac = 0;
        for (int c = 0; c < n; ++c) {
            if ((m >> c) & 1ULL) ac |= (static_cast<u128>(1) << (3 * c));
        }
        rd.add_cols[i] = ac;
        u64 rm = rev_mask(m, n);
        auto it = std::lower_bound(rd.masks.begin(), rd.masks.end(), rm);
        rd.rev_idx[i] = static_cast<u32>(it - rd.masks.begin());
    }

    for (u32 i = 0; i < rd.M; ++i) {
        if (i <= rd.rev_idx[i]) {
            u32 ci = static_cast<u32>(rd.canon_to_full.size());
            rd.canon_to_full.push_back(i);
            rd.is_pal.push_back(i == rd.rev_idx[i] ? 1 : 0);
            rd.full_to_canon[i] = ci;
            rd.full_to_canon[rd.rev_idx[i]] = ci;
        }
    }
    rd.C = static_cast<u32>(rd.canon_to_full.size());
    rd.compat_direct.resize(rd.C);
    rd.compat_mirror.resize(rd.C);

    auto gen_compat_canon = [&](u64 forbid_i, std::vector<u32>& out) {
        u64 avail = rd.board_mask ^ forbid_i;
        auto gen2 = [&](auto&& self, u64 rem_avail, int left, u64 m) -> void {
            if (left == 0) {
                auto it = std::lower_bound(rd.masks.begin(), rd.masks.end(), m);
                if (it != rd.masks.end() && *it == m) {
                    u32 j = static_cast<u32>(it - rd.masks.begin());
                    if (j <= rd.rev_idx[j]) {
                        out.push_back(rd.full_to_canon[j]);
                    }
                }
                return;
            }
            while (rem_avail) {
                int p = __builtin_ctzll(rem_avail);
                if (p + 2 * (left - 1) >= n) break;
                u64 next_avail = rem_avail & ~((p >= 62) ? (~0ULL) : ((1ULL << (p + 2)) - 1ULL));
                self(self, next_avail, left - 1, m | (1ULL << p));
                rem_avail &= rem_avail - 1ULL;
            }
        };
        gen2(gen2, avail, k, 0ULL);
        std::sort(out.begin(), out.end());
        out.shrink_to_fit();
    };

    std::atomic<size_t> total_edges{0};
    #pragma omp parallel for schedule(dynamic, 64)
    for (long long ci = 0; ci < static_cast<long long>(rd.C); ++ci) {
        u32 mi = rd.canon_to_full[ci];
        gen_compat_canon(rd.forbid[mi], rd.compat_direct[ci]);
        total_edges.fetch_add(rd.compat_direct[ci].size(), std::memory_order_relaxed);
        if (!rd.is_pal[ci]) {
            u32 rmi = rd.rev_idx[mi];
            gen_compat_canon(rd.forbid[rmi], rd.compat_mirror[ci]);
            total_edges.fetch_add(rd.compat_mirror[ci].size(), std::memory_order_relaxed);
        }
    }

    rd.pull_direct.resize(rd.C);
    rd.pull_mirror.resize(rd.C);
    for (u32 ci = 0; ci < rd.C; ++ci) {
        for (u32 cj : rd.compat_direct[ci]) rd.pull_direct[cj].push_back(ci);
        for (u32 cj : rd.compat_mirror[ci]) rd.pull_mirror[cj].push_back(ci);
    }

    if (verbose) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  [init] full_rows=" << rd.M
                  << " | canon_rows=" << rd.C
                  << " | push_edges=" << total_edges.load()
                  << " | " << std::fixed << std::setprecision(2) << sec << "s" << std::endl;
    }
    return rd;
}

static inline bool is_feasible(u128 ncols, u64 m, u64 f, int rem, int n, int k) {
    const int max_even = (rem + 1) / 2;
    const int max_blk = rem / 2;
    const int two_k = 2 * k;
    int prev_col = 0;
    for (int c = 0; c < n; ++c) {
        int col_c = static_cast<int>(static_cast<u64>(ncols >> (3 * c)) & 7ULL);
        int need_c = k - col_c;
        int avail_c = ((f >> c) & 1ULL) ? max_blk : max_even;
        if (need_c > avail_c) return false;
        if (c > 0) {
            int need_pair = two_k - prev_col - col_c;
            int avail_p = (((m >> (c - 1)) & 3ULL) != 0ULL) ? max_blk : max_even;
            if (need_pair > avail_p) return false;
        }
        prev_col = col_c;
    }
    return true;
}

static inline u128 get_at_max(u128 cols, int k, u128 lane_low) {
    u128 b0 = cols & lane_low;
    u128 b1 = (cols >> 1) & lane_low;
    u128 b2 = (cols >> 2) & lane_low;
    u128 t0 = (k & 1) ? b0 : (lane_low ^ b0);
    u128 t1 = (k & 2) ? b1 : (lane_low ^ b1);
    u128 t2 = (k & 4) ? b2 : (lane_low ^ b2);
    return t0 & t1 & t2;
}

template <typename ColT>
static void coalesce(std::vector<State<ColT>>& out) {
    if (out.size() <= 1) return;
    std::sort(out.begin(), out.end(),
              [](const State<ColT>& a, const State<ColT>& b) { return a.cols < b.cols; });
    size_t w = 0;
    for (size_t i = 1; i < out.size(); ++i) {
        if (out[i].cols == out[w].cols) {
            if (out[w].ways > UINT64_MAX - out[i].ways) {
                std::cerr << "ERROR: u64 ways overflow!\n";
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

static std::string opt_ckpt_path(const Options& opts, int k, int n, int H) {
    return join_path(opts.checkpoint_dir,
                     "opt_ckpt_k" + std::to_string(k) + "_n" + std::to_string(n) + "_H" + std::to_string(H) + ".bin");
}

static std::string half_ckpt_path(const Options& opts, int k, int n, int H) {
    return join_path(opts.checkpoint_dir,
                     "opt_half_k" + std::to_string(k) + "_n" + std::to_string(n) + "_H" + std::to_string(H) + ".bin");
}

template <typename ColT>
static void write_dp_header(std::ofstream& ofs, int k, int n, int H, int completed_r, u32 C) {
    u64 magic = OPT_CKPT_MAGIC;
    int32_t ik = k, in = n, ih = H, ir = completed_r;
    u32 col_bytes = static_cast<u32>(sizeof(ColT));
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&ik), sizeof(ik));
    ofs.write(reinterpret_cast<const char*>(&in), sizeof(in));
    ofs.write(reinterpret_cast<const char*>(&ih), sizeof(ih));
    ofs.write(reinterpret_cast<const char*>(&ir), sizeof(ir));
    ofs.write(reinterpret_cast<const char*>(&C), sizeof(C));
    ofs.write(reinterpret_cast<const char*>(&col_bytes), sizeof(col_bytes));
}

template <typename ColT>
static bool read_dp_header(std::ifstream& ifs, int k, int n, int H, u32 C, int& completed_r) {
    u64 magic = 0;
    int32_t ik = 0, in = 0, ih = 0, ir = 0;
    u32 ic = 0, col_bytes = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    ifs.read(reinterpret_cast<char*>(&ik), sizeof(ik));
    ifs.read(reinterpret_cast<char*>(&in), sizeof(in));
    ifs.read(reinterpret_cast<char*>(&ih), sizeof(ih));
    ifs.read(reinterpret_cast<char*>(&ir), sizeof(ir));
    ifs.read(reinterpret_cast<char*>(&ic), sizeof(ic));
    ifs.read(reinterpret_cast<char*>(&col_bytes), sizeof(col_bytes));
    if (!ifs || magic != OPT_CKPT_MAGIC || ik != k || in != n || ih != H || ic != C ||
        col_bytes != sizeof(ColT) || ir < 1 || ir > H) {
        return false;
    }
    completed_r = ir;
    return true;
}

template <typename ColT>
static bool dump_ram_dp(const std::string& path, int k, int n, int H, int completed_r, u32 C,
                        const std::vector<std::vector<State<ColT>>>& dp) {
    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    write_dp_header<ColT>(ofs, k, n, H, completed_r, C);
    for (u32 ci = 0; ci < C; ++ci) {
        u64 len = static_cast<u64>(dp[ci].size());
        ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
        if (len > 0) {
            ofs.write(reinterpret_cast<const char*>(dp[ci].data()),
                      static_cast<std::streamsize>(len * sizeof(State<ColT>)));
        }
    }
    ofs.close();
    if (!ofs) return false;
    replace_file(tmp, path);
    return true;
}

template <typename ColT>
static bool save_half_file(const std::string& path, int k, int n, int H, u32 C,
                           const std::vector<std::pair<u32, State<ColT>>>& items) {
    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    u64 magic = HALF_CKPT_MAGIC;
    int32_t ik = k, in = n, ih = H;
    u32 col_bytes = static_cast<u32>(sizeof(ColT));
    u64 len = static_cast<u64>(items.size());
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&ik), sizeof(ik));
    ofs.write(reinterpret_cast<const char*>(&in), sizeof(in));
    ofs.write(reinterpret_cast<const char*>(&ih), sizeof(ih));
    ofs.write(reinterpret_cast<const char*>(&C), sizeof(C));
    ofs.write(reinterpret_cast<const char*>(&col_bytes), sizeof(col_bytes));
    ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
    if (len > 0) {
        ofs.write(reinterpret_cast<const char*>(items.data()),
                  static_cast<std::streamsize>(len * sizeof(std::pair<u32, State<ColT>>)));
    }
    ofs.close();
    if (!ofs) return false;
    replace_file(tmp, path);
    return true;
}

template <typename ColT>
struct HalfResult {
    bool on_disk = false;
    std::string disk_path;
    size_t canon_entries = 0;
    std::vector<Entry<ColT>> ram_entries; // already expanded to full masks
};

static inline bool has_in_range(const std::vector<u32>& v, u32 lo, u32 hi) {
    if (v.empty() || lo >= hi) return false;
    auto it = std::lower_bound(v.begin(), v.end(), lo);
    return it != v.end() && *it < hi;
}

template <typename ColT>
static bool run_multipass_disk_row(const RowData<ColT>& rd, int r, int H,
                                   const std::string& cur_path, const std::string& next_path,
                                   size_t prev_entries, const Options& opts,
                                   size_t& out_entries, u64& out_max_ways, int& out_passes) {
    const int n = rd.n;
    const int k = rd.k;
    const u32 C = rd.C;
    const int rem = n - r;

    int G = opts.passes_override;
    if (G <= 0) {
        if (prev_entries < 60000000ULL) G = 4;
        else if (prev_entries < 150000000ULL) G = 8;
        else if (prev_entries < 350000000ULL) G = 16;
        else G = 32;
    }
    G = std::max(1, std::min(G, static_cast<int>(C)));
    out_passes = G;

    const u32 slice = (C + static_cast<u32>(G) - 1u) / static_cast<u32>(G);

    std::ofstream ofs(next_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::cerr << "ERROR: cannot open " << next_path << "\n";
        std::exit(3);
    }
    write_dp_header<ColT>(ofs, k, n, H, r, C);

    size_t total_entries = 0;
    u64 max_ways = 0;
    const u64 max_single_file_bytes = static_cast<u64>(opts.max_disk_gb * 1024.0 * 1024.0 * 1024.0);
    u64 approx_written = 0;

    std::vector<std::pair<u32, State<ColT>>> batch;
    batch.reserve(PASS_BATCH_SIZE);
    std::vector<State<ColT>> row_buf;

    for (int g = 0; g < G; ++g) {
        u32 cj_lo = static_cast<u32>(g) * slice;
        u32 cj_hi = std::min(C, cj_lo + slice);
        if (cj_lo >= cj_hi) continue;
        u32 slen = cj_hi - cj_lo;

        std::vector<std::vector<State<ColT>>> local_dp(slen);

        auto process_batch = [&]() {
            if (batch.empty()) return;
            #pragma omp parallel num_threads(opts.build_threads)
            {
                int tid = omp_get_thread_num();
                int nthr = omp_get_num_threads();
                u32 chunk = (slen + static_cast<u32>(nthr) - 1u) / static_cast<u32>(nthr);
                u32 t_lo = cj_lo + static_cast<u32>(tid) * chunk;
                u32 t_hi = std::min(cj_hi, t_lo + chunk);
                if (t_lo < t_hi) {
                    for (size_t idx = 0; idx < batch.size(); ++idx) {
                        const u32 ci = batch[idx].first;
                        const u128 cols = batch[idx].second.cols.val();
                        const u64 ways = batch[idx].second.ways;

                        // Direct transitions
                        const auto& vd = rd.compat_direct[ci];
                        auto it = std::lower_bound(vd.begin(), vd.end(), t_lo);
                        if (it != vd.end() && *it < t_hi) {
                            const u128 at_max = get_at_max(cols, k, rd.lane_low);
                            for (; it != vd.end() && *it < t_hi; ++it) {
                                u32 cj = *it;
                                u32 mj = rd.canon_to_full[cj];
                                u128 ac = rd.add_cols[mj];
                                if ((at_max & ac) != 0) continue;
                                u128 ncols = cols + ac;
                                if (!is_feasible(ncols, rd.masks[mj], rd.forbid[mj], rem, n, k)) continue;
                                auto& out = local_dp[cj - cj_lo];
                                out.push_back({ColT::from_u128(ncols), ways});
                                if (out.size() >= IN_PASS_COALESCE) coalesce(out);
                            }
                        }

                        // Mirror transitions (only for non-palindromic ci)
                        const auto& vm = rd.compat_mirror[ci];
                        if (!vm.empty()) {
                            auto itm = std::lower_bound(vm.begin(), vm.end(), t_lo);
                            if (itm != vm.end() && *itm < t_hi) {
                                const u128 rcols = rev_cols(cols, n);
                                const u128 rat_max = get_at_max(rcols, k, rd.lane_low);
                                for (; itm != vm.end() && *itm < t_hi; ++itm) {
                                    u32 cj = *itm;
                                    u32 mj = rd.canon_to_full[cj];
                                    u128 ac = rd.add_cols[mj];
                                    if ((rat_max & ac) != 0) continue;
                                    u128 ncols = rcols + ac;
                                    if (!is_feasible(ncols, rd.masks[mj], rd.forbid[mj], rem, n, k)) continue;
                                    auto& out = local_dp[cj - cj_lo];
                                    out.push_back({ColT::from_u128(ncols), ways});
                                    if (out.size() >= IN_PASS_COALESCE) coalesce(out);
                                }
                            }
                        }
                    }
                }
            }
            batch.clear();
        };

        std::ifstream ifs(cur_path, std::ios::binary);
        int comp_r = 0;
        if (!ifs || !read_dp_header<ColT>(ifs, k, n, H, C, comp_r)) {
            std::cerr << "ERROR: cannot read " << cur_path << "\n";
            std::exit(3);
        }

        for (u32 ci = 0; ci < C; ++ci) {
            u64 len = 0;
            ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
            if (!ifs) {
                std::cerr << "ERROR: truncated dp file at ci=" << ci << "\n";
                std::exit(3);
            }
            if (len == 0) continue;
            bool need = has_in_range(rd.compat_direct[ci], cj_lo, cj_hi) ||
                        has_in_range(rd.compat_mirror[ci], cj_lo, cj_hi);
            if (!need) {
                ifs.seekg(static_cast<std::streamoff>(len * sizeof(State<ColT>)), std::ios::cur);
                continue;
            }
            row_buf.resize(static_cast<size_t>(len));
            ifs.read(reinterpret_cast<char*>(row_buf.data()),
                     static_cast<std::streamsize>(len * sizeof(State<ColT>)));
            if (!ifs) {
                std::cerr << "ERROR: truncated dp states at ci=" << ci << "\n";
                std::exit(3);
            }
            for (size_t i = 0; i < row_buf.size(); ++i) {
                batch.push_back({ci, row_buf[i]});
                if (batch.size() >= PASS_BATCH_SIZE) {
                    process_batch();
                }
            }
        }
        ifs.close();
        if (!batch.empty()) process_batch();

        #pragma omp parallel for schedule(dynamic, 16) num_threads(opts.build_threads)
        for (long long idx = 0; idx < static_cast<long long>(slen); ++idx) {
            coalesce(local_dp[idx]);
        }

        for (u32 idx = 0; idx < slen; ++idx) {
            u64 len = static_cast<u64>(local_dp[idx].size());
            ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
            approx_written += sizeof(len);
            if (len > 0) {
                u64 bytes = len * sizeof(State<ColT>);
                ofs.write(reinterpret_cast<const char*>(local_dp[idx].data()),
                          static_cast<std::streamsize>(bytes));
                approx_written += bytes;
                total_entries += static_cast<size_t>(len);
                for (const auto& st : local_dp[idx]) {
                    if (st.ways > max_ways) max_ways = st.ways;
                }
            }
        }

        std::vector<std::vector<State<ColT>>>().swap(local_dp);

        if (approx_written > max_single_file_bytes) {
            ofs.close();
            std::remove(next_path.c_str());
            std::remove(cur_path.c_str());
            return false;
        }
    }

    ofs.close();
    replace_file(next_path, cur_path);
    out_entries = total_entries;
    out_max_ways = max_ways;
    return true;
}

template <typename ColT>
static void expand_canon_to_ram(const RowData<ColT>& rd,
                                const std::vector<std::vector<State<ColT>>>& dp,
                                std::vector<Entry<ColT>>& out) {
    size_t est = 0;
    for (u32 ci = 0; ci < rd.C; ++ci) {
        est += dp[ci].size() * (rd.is_pal[ci] ? 1 : 2);
    }
    out.reserve(est);
    for (u32 ci = 0; ci < rd.C; ++ci) {
        u32 mi = rd.canon_to_full[ci];
        bool pal = (rd.is_pal[ci] != 0);
        u32 rmi = pal ? mi : rd.rev_idx[mi];
        for (const auto& st : dp[ci]) {
            out.push_back({st.cols, st.ways, mi});
            if (!pal) {
                out.push_back({ColT::from_u128(rev_cols(st.cols.val(), rd.n)), st.ways, rmi});
            }
        }
    }
}

template <typename ColT>
static HalfResult<ColT> build_half(const RowData<ColT>& rd, int H, const std::string& tag,
                                   const Options& opts, bool verbose) {
    const int n = rd.n;
    const int k = rd.k;
    const u32 C = rd.C;
    const size_t disk_threshold_bytes = opts.disk_threshold_mb * 1024ULL * 1024ULL;
    const std::string cur_path = join_path(opts.work_dir, "opt_cur_" + tag + ".bin");
    const std::string next_path = join_path(opts.work_dir, "opt_next_" + tag + ".bin");
    const std::string ckpt = opt_ckpt_path(opts, k, n, H);

    HalfResult<ColT> hr;
    bool on_disk = false;
    int start_r = 2;
    std::vector<std::vector<State<ColT>>> dp;
    size_t dp_total = 0;

    if (opts.use_ckpt && file_exists(ckpt)) {
        std::ifstream cifs(ckpt, std::ios::binary);
        int comp_r = 0;
        if (cifs && read_dp_header<ColT>(cifs, k, n, H, C, comp_r)) {
            cifs.close();
            replace_file(ckpt, cur_path);
            on_disk = true;
            start_r = comp_r + 1;
            if (verbose) {
                std::cout << "  [half H=" << H << "] resumed from checkpoint row="
                          << comp_r << "/" << H << std::endl;
            }
            if (comp_r == H) {
                hr.on_disk = true;
                hr.disk_path = cur_path;
                return hr;
            }
        }
    }

    if (!on_disk) {
        dp.assign(C, {});
        for (u32 ci = 0; ci < C; ++ci) {
            u32 mi = rd.canon_to_full[ci];
            if (is_feasible(rd.add_cols[mi], rd.masks[mi], rd.forbid[mi], n - 1, n, k)) {
                dp[ci].push_back({ColT::from_u128(rd.add_cols[mi]), 1ULL});
                ++dp_total;
            }
        }
    }

    for (int r = start_r; r <= H; ++r) {
        auto tr0 = std::chrono::steady_clock::now();
        const int rem = n - r;

        if (!on_disk && (dp_total * sizeof(State<ColT>) > disk_threshold_bytes || opts.disk_threshold_mb == 0)) {
            if (!dump_ram_dp(cur_path, k, n, H, r - 1, C, dp)) {
                std::cerr << "ERROR: cannot dump ram dp to " << cur_path << "\n";
                std::exit(3);
            }
            std::vector<std::vector<State<ColT>>>().swap(dp);
            on_disk = true;
            if (verbose) {
                std::cout << "  [half H=" << H << "] switched to zero-shard SSD mode before row "
                          << r << "/" << H << std::endl;
            }
        }

        u64 max_ways = 0;
        if (!on_disk) {
            std::vector<std::vector<State<ColT>>> next_dp(C);
            std::atomic<size_t> next_entries{0};
            std::atomic<bool> switch_to_disk{false};

            #pragma omp parallel for schedule(dynamic, 16) num_threads(opts.build_threads)
            for (long long cj = 0; cj < static_cast<long long>(C); ++cj) {
                if (switch_to_disk.load(std::memory_order_relaxed)) continue;
                u32 mj = rd.canon_to_full[cj];
                const u64 m = rd.masks[mj];
                const u64 f = rd.forbid[mj];
                const u128 ac = rd.add_cols[mj];
                auto& out = next_dp[cj];
                size_t unreported = 0;

                for (u32 ci : rd.pull_direct[cj]) {
                    if (switch_to_disk.load(std::memory_order_relaxed)) break;
                    const auto& src = dp[ci];
                    for (const auto& kv : src) {
                        u128 cols = kv.cols.val();
                        if ((get_at_max(cols, k, rd.lane_low) & ac) != 0) continue;
                        u128 ncols = cols + ac;
                        if (!is_feasible(ncols, m, f, rem, n, k)) continue;
                        out.push_back({ColT::from_u128(ncols), kv.ways});
                        if (++unreported >= 4096) {
                            size_t cur = next_entries.fetch_add(unreported, std::memory_order_relaxed) + unreported;
                            unreported = 0;
                            if ((dp_total + cur) * sizeof(State<ColT>) > disk_threshold_bytes * 2) {
                                switch_to_disk.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                    if (out.size() >= IN_PASS_COALESCE) {
                        if (unreported > 0) {
                            next_entries.fetch_add(unreported, std::memory_order_relaxed);
                            unreported = 0;
                        }
                        size_t before = out.size();
                        coalesce(out);
                        size_t after = out.size();
                        if (before > after) next_entries.fetch_sub(before - after, std::memory_order_relaxed);
                    }
                }

                for (u32 ci : rd.pull_mirror[cj]) {
                    if (switch_to_disk.load(std::memory_order_relaxed)) break;
                    const auto& src = dp[ci];
                    for (const auto& kv : src) {
                        u128 rcols = rev_cols(kv.cols.val(), n);
                        if ((get_at_max(rcols, k, rd.lane_low) & ac) != 0) continue;
                        u128 ncols = rcols + ac;
                        if (!is_feasible(ncols, m, f, rem, n, k)) continue;
                        out.push_back({ColT::from_u128(ncols), kv.ways});
                        if (++unreported >= 4096) {
                            size_t cur = next_entries.fetch_add(unreported, std::memory_order_relaxed) + unreported;
                            unreported = 0;
                            if ((dp_total + cur) * sizeof(State<ColT>) > disk_threshold_bytes * 2) {
                                switch_to_disk.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                    if (out.size() >= IN_PASS_COALESCE) {
                        if (unreported > 0) {
                            next_entries.fetch_add(unreported, std::memory_order_relaxed);
                            unreported = 0;
                        }
                        size_t before = out.size();
                        coalesce(out);
                        size_t after = out.size();
                        if (before > after) next_entries.fetch_sub(before - after, std::memory_order_relaxed);
                    }
                }

                if (unreported > 0) next_entries.fetch_add(unreported, std::memory_order_relaxed);
                if (!switch_to_disk.load(std::memory_order_relaxed)) {
                    size_t before = out.size();
                    coalesce(out);
                    size_t after = out.size();
                    if (before > after) next_entries.fetch_sub(before - after, std::memory_order_relaxed);
                    out.shrink_to_fit();
                }
            }

            if (switch_to_disk.load()) {
                std::vector<std::vector<State<ColT>>>().swap(next_dp);
                if (!dump_ram_dp(cur_path, k, n, H, r - 1, C, dp)) {
                    std::cerr << "ERROR: cannot dump ram dp to " << cur_path << "\n";
                    std::exit(3);
                }
                std::vector<std::vector<State<ColT>>>().swap(dp);
                on_disk = true;
                if (verbose) {
                    std::cout << "  [half H=" << H << "] mid-row switch to zero-shard SSD mode at row "
                              << r << "/" << H << std::endl;
                }
            } else {
                dp.swap(next_dp);
                std::vector<std::vector<State<ColT>>>().swap(next_dp);
                dp_total = 0;
                for (const auto& v : dp) {
                    dp_total += v.size();
                    for (const auto& s : v) {
                        if (s.ways > max_ways) max_ways = s.ways;
                    }
                }
                if (verbose) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
                    double mb = dp_total * sizeof(State<ColT>) / (1024.0 * 1024.0);
                    std::cout << "  [half H=" << H << "] row " << r << "/" << H
                              << " | canon_entries=" << dp_total
                              << " | max_ways=" << max_ways
                              << " | mode=ram | ram~" << std::fixed << std::setprecision(1) << mb << " MB"
                              << " | " << std::setprecision(2) << sec << "s" << std::endl;
                }
            }
        }

        if (on_disk) {
            int used_passes = 0;
            bool ok = run_multipass_disk_row(rd, r, H, cur_path, next_path, dp_total, opts,
                                             dp_total, max_ways, used_passes);
            if (!ok) {
                std::cout << "ABORT_DISK_LIMIT k=" << k << " n=" << n << " H=" << H
                          << " row=" << r << "/" << H
                          << " max_gb=" << std::fixed << std::setprecision(1) << opts.max_disk_gb
                          << std::endl;
                std::exit(12);
            }
            if (verbose) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
                double mb = file_size_bytes(cur_path) / (1024.0 * 1024.0);
                std::cout << "  [half H=" << H << "] row " << r << "/" << H
                          << " | canon_entries=" << dp_total
                          << " | max_ways=" << max_ways
                          << " | mode=ssd(" << used_passes << "p) | file~" << std::fixed << std::setprecision(1) << mb << " MB"
                          << " | " << std::setprecision(2) << sec << "s" << std::endl;
            }
        }

        if (opts.max_seconds > 0.0 && r < H && elapsed_since_start(opts) >= opts.max_seconds) {
            if (opts.use_ckpt) {
                if (!on_disk) {
                    dump_ram_dp(ckpt, k, n, H, r, C, dp);
                } else {
                    replace_file(cur_path, ckpt);
                }
                std::cout << "CHECKPOINT_SAVED path=" << ckpt
                          << " row=" << r << "/" << H
                          << " entries=" << dp_total << std::endl;
                std::exit(10);
            }
            std::cout << "ABORT_TIME_LIMIT k=" << k << " n=" << n << " H=" << H
                      << " row=" << r << "/" << H << std::endl;
            std::exit(10);
        }
    }

    if (opts.use_ckpt) std::remove(ckpt.c_str());

    hr.canon_entries = dp_total;
    if (on_disk) {
        hr.on_disk = true;
        hr.disk_path = cur_path;
    } else {
        hr.on_disk = false;
        expand_canon_to_ram(rd, dp, hr.ram_entries);
        std::vector<std::vector<State<ColT>>>().swap(dp);
    }
    return hr;
}

template <typename ColT>
static std::vector<Group<ColT>> build_groups(const std::vector<Entry<ColT>>& entries) {
    std::vector<Group<ColT>> groups;
    if (entries.empty()) return groups;
    size_t start = 0;
    ColT cur = entries[0].cols;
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

template <typename ColT>
static u128 join_halves_ram(const RowData<ColT>& rd,
                            const std::vector<Entry<ColT>>& top, const std::vector<Group<ColT>>& g_top,
                            const std::vector<Entry<ColT>>& bot, const std::vector<Group<ColT>>& g_bot) {
    const int nthreads = omp_get_max_threads();
    std::vector<u128> thread_acc(nthreads, 0);

    const size_t G = g_top.size();
    #pragma omp parallel for schedule(dynamic, 128)
    for (long long gi = 0; gi < static_cast<long long>(G); ++gi) {
        const auto& gt = g_top[gi];
        const ColT comp = ColT::from_u128(rd.full_cols - gt.cols.val());
        auto it = std::lower_bound(g_bot.begin(), g_bot.end(), comp,
                                   [](const Group<ColT>& g, const ColT& val) { return g.cols < val; });
        if (it == g_bot.end() || it->cols != comp) continue;

        u128 local = 0;
        const size_t bs = it->start, be = it->end;
        for (size_t i = gt.start; i < gt.end; ++i) {
            const u64 m1 = rd.masks[top[i].mask_idx];
            const u128 w1 = top[i].ways;
            for (size_t j = bs; j < be; ++j) {
                if ((m1 & rd.forbid[bot[j].mask_idx]) == 0ULL) {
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

// Bucket mode: 0 = symmetric min(c, F-c), 1 = top (c), 2 = bot (F-c)
// Expands canonical states on the fly when streaming from disk!
template <typename ColT>
static void bucket_half_to_disk(const RowData<ColT>& rd, const HalfResult<ColT>& hr,
                                int H, int mode, const std::string& prefix,
                                const std::string& work_dir) {
    std::vector<std::ofstream> bofs(NUM_JOIN_BUCKETS);
    for (int b = 0; b < NUM_JOIN_BUCKETS; ++b) {
        bofs[b].open(join_path(work_dir, prefix + "_b" + std::to_string(b) + ".bin"),
                     std::ios::binary | std::ios::trunc);
    }

    std::vector<std::vector<Entry<ColT>>> bufs(NUM_JOIN_BUCKETS);
    for (int b = 0; b < NUM_JOIN_BUCKETS; ++b) bufs[b].reserve(4096);

    auto push_entry = [&](const Entry<ColT>& e) {
        u128 cv = e.cols.val();
        u128 key_v = cv;
        if (mode == 0) {
            u128 comp = rd.full_cols - cv;
            if (comp < cv) key_v = comp;
        } else if (mode == 2) {
            key_v = rd.full_cols - cv;
        }
        int b = static_cast<int>(ColT::from_u128(key_v).hash() & (NUM_JOIN_BUCKETS - 1));
        bufs[b].push_back(e);
        if (bufs[b].size() >= 4096) {
            bofs[b].write(reinterpret_cast<const char*>(bufs[b].data()),
                          static_cast<std::streamsize>(bufs[b].size() * sizeof(Entry<ColT>)));
            bufs[b].clear();
        }
    };

    if (hr.on_disk) {
        std::ifstream ifs(hr.disk_path, std::ios::binary);
        int comp_r = 0;
        if (!ifs || !read_dp_header<ColT>(ifs, rd.k, rd.n, H, rd.C, comp_r)) {
            std::cerr << "ERROR: cannot read " << hr.disk_path << " for bucketing\n";
            std::exit(3);
        }
        std::vector<State<ColT>> row_buf;
        for (u32 ci = 0; ci < rd.C; ++ci) {
            u64 len = 0;
            ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
            if (len == 0) continue;
            row_buf.resize(static_cast<size_t>(len));
            ifs.read(reinterpret_cast<char*>(row_buf.data()),
                     static_cast<std::streamsize>(len * sizeof(State<ColT>)));
            u32 mi = rd.canon_to_full[ci];
            bool pal = (rd.is_pal[ci] != 0);
            u32 rmi = pal ? mi : rd.rev_idx[mi];
            for (const auto& st : row_buf) {
                push_entry({st.cols, st.ways, mi});
                if (!pal) {
                    push_entry({ColT::from_u128(rev_cols(st.cols.val(), rd.n)), st.ways, rmi});
                }
            }
        }
        ifs.close();
        std::remove(hr.disk_path.c_str());
    } else {
        for (const auto& e : hr.ram_entries) push_entry(e);
    }

    for (int b = 0; b < NUM_JOIN_BUCKETS; ++b) {
        if (!bufs[b].empty()) {
            bofs[b].write(reinterpret_cast<const char*>(bufs[b].data()),
                          static_cast<std::streamsize>(bufs[b].size() * sizeof(Entry<ColT>)));
        }
        bofs[b].close();
    }
}

template <typename ColT>
static std::vector<Entry<ColT>> load_and_delete_bucket(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    std::streamsize sz = ifs ? static_cast<std::streamsize>(ifs.tellg()) : 0;
    std::vector<Entry<ColT>> vec;
    if (sz > 0) {
        size_t count = static_cast<size_t>(sz) / sizeof(Entry<ColT>);
        ifs.seekg(0, std::ios::beg);
        vec.resize(count);
        ifs.read(reinterpret_cast<char*>(vec.data()),
                 static_cast<std::streamsize>(count * sizeof(Entry<ColT>)));
    }
    ifs.close();
    std::remove(path.c_str());
    return vec;
}

struct SolveResult {
    u128 ans = 0;
    size_t top_canon = 0;
    size_t bot_canon = 0;
    double elapsed_sec = 0.0;
};

template <typename ColT>
static SolveResult solve_case_t(int k, int n, int h1, const Options& opts, bool verbose) {
    auto t0 = std::chrono::steady_clock::now();
    int h2 = n - h1;

    if (verbose) {
        std::cout << "Solving k=" << k << " n=" << n << " (split " << h1 << "+" << h2
                  << ", mirror=ON, zero_shard=ON, col_bytes=" << sizeof(ColT)
                  << ", state_bytes=" << sizeof(State<ColT>)
                  << ", threads=" << opts.build_threads
                  << ", disk_thr_mb=" << opts.disk_threshold_mb
                  << ", max_disk_gb=" << opts.max_disk_gb << ")" << std::endl;
    }

    RowData<ColT> rd = init_rows<ColT>(n, k, verbose);
    SolveResult res{};

    if (h1 == h2) {
        HalfResult<ColT> top = build_half(rd, h1, "sym", opts, verbose);
        res.top_canon = res.bot_canon = top.canon_entries;
        auto tj = std::chrono::steady_clock::now();
        if (!top.on_disk) {
            std::sort(top.ram_entries.begin(), top.ram_entries.end(),
                      [](const Entry<ColT>& a, const Entry<ColT>& b) { return a.cols < b.cols; });
            auto g_top = build_groups(top.ram_entries);
            res.ans = join_halves_ram(rd, top.ram_entries, g_top, top.ram_entries, g_top);
            if (verbose) {
                double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
                std::cout << "  [join ram] unique_cols=" << g_top.size()
                          << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
            }
        } else {
            bucket_half_to_disk(rd, top, h1, 0, "sym", opts.work_dir);
            u128 acc = 0;
            for (int b = 0; b < NUM_JOIN_BUCKETS; ++b) {
                auto bp = join_path(opts.work_dir, "sym_b" + std::to_string(b) + ".bin");
                auto entries = load_and_delete_bucket<ColT>(bp);
                if (entries.empty()) continue;
                std::sort(entries.begin(), entries.end(),
                          [](const Entry<ColT>& a, const Entry<ColT>& b) { return a.cols < b.cols; });
                auto groups = build_groups(entries);
                acc += join_halves_ram(rd, entries, groups, entries, groups);
            }
            res.ans = acc;
            if (verbose) {
                double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
                std::cout << "  [join disk] buckets=" << NUM_JOIN_BUCKETS
                          << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
            }
        }
        if (opts.use_ckpt) std::remove(opt_ckpt_path(opts, k, n, h1).c_str());
    } else {
        int first_h = std::max(h1, h2);
        int second_h = std::min(h1, h2);
        std::string first_prefix = (h2 > h1) ? "bot" : "top";
        std::string second_prefix = (h2 > h1) ? "top" : "bot";
        int first_mode = (h2 > h1) ? 2 : 1;
        int second_mode = (h2 > h1) ? 1 : 2;

        HalfResult<ColT> first = build_half(rd, first_h, first_prefix, opts, verbose);

        if (opts.max_seconds > 0.0 && elapsed_since_start(opts) >= opts.max_seconds) {
            if (opts.use_ckpt && first.on_disk) {
                std::string cp = opt_ckpt_path(opts, k, n, first_h);
                replace_file(first.disk_path, cp);
                std::cout << "CHECKPOINT_SAVED_HALF path=" << cp
                          << " H=" << first_h << " entries=" << first.canon_entries << std::endl;
                std::exit(10);
            }
            std::cout << "ABORT_TIME_LIMIT k=" << k << " n=" << n << " H=" << first_h << std::endl;
            std::exit(10);
        }

        bool use_disk_join = first.on_disk;
        if (use_disk_join) {
            bucket_half_to_disk(rd, first, first_h, first_mode, first_prefix, opts.work_dir);
        }

        HalfResult<ColT> second = build_half(rd, second_h, second_prefix, opts, verbose);
        if (second.on_disk && !use_disk_join) {
            use_disk_join = true;
            bucket_half_to_disk(rd, first, first_h, first_mode, first_prefix, opts.work_dir);
            std::vector<Entry<ColT>>().swap(first.ram_entries);
        }

        if (h2 > h1) {
            res.top_canon = second.canon_entries;
            res.bot_canon = first.canon_entries;
        } else {
            res.top_canon = first.canon_entries;
            res.bot_canon = second.canon_entries;
        }

        auto tj = std::chrono::steady_clock::now();
        if (!use_disk_join) {
            std::sort(first.ram_entries.begin(), first.ram_entries.end(),
                      [](const Entry<ColT>& a, const Entry<ColT>& b) { return a.cols < b.cols; });
            std::sort(second.ram_entries.begin(), second.ram_entries.end(),
                      [](const Entry<ColT>& a, const Entry<ColT>& b) { return a.cols < b.cols; });
            auto g_first = build_groups(first.ram_entries);
            auto g_second = build_groups(second.ram_entries);
            res.ans = (h2 > h1)
                ? join_halves_ram(rd, second.ram_entries, g_second, first.ram_entries, g_first)
                : join_halves_ram(rd, first.ram_entries, g_first, second.ram_entries, g_second);
            if (verbose) {
                double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
                std::cout << "  [join ram] cols=(" << g_first.size() << "," << g_second.size() << ")"
                          << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
            }
        } else {
            bucket_half_to_disk(rd, second, second_h, second_mode, second_prefix, opts.work_dir);
            std::vector<Entry<ColT>>().swap(second.ram_entries);
            u128 acc = 0;
            for (int b = 0; b < NUM_JOIN_BUCKETS; ++b) {
                auto tp = join_path(opts.work_dir, "top_b" + std::to_string(b) + ".bin");
                auto bp = join_path(opts.work_dir, "bot_b" + std::to_string(b) + ".bin");
                auto top_e = load_and_delete_bucket<ColT>(tp);
                auto bot_e = load_and_delete_bucket<ColT>(bp);
                if (top_e.empty() || bot_e.empty()) continue;
                std::sort(top_e.begin(), top_e.end(),
                          [](const Entry<ColT>& a, const Entry<ColT>& b) { return a.cols < b.cols; });
                std::sort(bot_e.begin(), bot_e.end(),
                          [](const Entry<ColT>& a, const Entry<ColT>& b) { return a.cols < b.cols; });
                auto g_top = build_groups(top_e);
                auto g_bot = build_groups(bot_e);
                acc += join_halves_ram(rd, top_e, g_top, bot_e, g_bot);
            }
            res.ans = acc;
            if (verbose) {
                double sj = std::chrono::duration<double>(std::chrono::steady_clock::now() - tj).count();
                std::cout << "  [join disk] buckets=" << NUM_JOIN_BUCKETS
                          << " | " << std::fixed << std::setprecision(2) << sj << "s" << std::endl;
            }
        }

        if (opts.use_ckpt) {
            std::remove(opt_ckpt_path(opts, k, n, first_h).c_str());
            std::remove(opt_ckpt_path(opts, k, n, second_h).c_str());
        }
    }

    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static SolveResult solve_case(int k, int n, int h1, const Options& opts, bool verbose) {
    if (k < 1 || k > 7) {
        std::cerr << "ERROR: k must be in 1..7 (3 bits/col)\n";
        std::exit(1);
    }
    if (n <= 21) {
        return solve_case_t<Col64>(k, n, h1, opts, verbose);
    } else if (n <= 42) {
        return solve_case_t<Col128>(k, n, h1, opts, verbose);
    } else {
        std::cerr << "ERROR: n must be <= 42\n";
        std::exit(1);
    }
}

static bool run_verify(const Options& base_opts) {
    bool all_ok = true;
    struct Test { int k; int n; int h1; size_t thr_mb; int passes; const char* expected; const char* mode; };
    std::vector<Test> tests = {
        {3, 14, 7,  0,   4, "596777194",     "forced-ssd-sym"},
        {4, 17, 8,  0,   4, "3758020",       "forced-ssd-asym"},
        {4, 18, 9,  20,  4, "4129010487918", "ssd-sym"},
        {4, 18, 8,  20,  4, "4129010487918", "ssd-asym"},
        {5, 21, 10, 0,   4, "457984200",     "forced-ssd-asym"},
        {6, 25, 12, 700, 0, "76158184844",   "ram-mirror-col128"},
        {7, 28, 14, 700, 0, "2",             "ram-mirror-k7"},
    };
    std::cout << "=== VERIFYING solver_opt.exe (MIRROR + ZERO-SHARD SSD) ===" << std::endl;
    for (const auto& tc : tests) {
        Options o = base_opts;
        o.disk_threshold_mb = tc.thr_mb;
        o.passes_override = tc.passes;
        o.max_seconds = 0.0;
        o.use_ckpt = false;
        auto r = solve_case(tc.k, tc.n, tc.h1, o, false);
        std::string got = to_str(r.ans);
        bool ok = (got == tc.expected);
        if (!ok) all_ok = false;
        std::cout << tc.mode << " | k=" << tc.k << " n=" << tc.n
                  << " (" << tc.h1 << "+" << (tc.n - tc.h1) << ")"
                  << " | got=" << got
                  << " | match=" << (ok ? "PASS" : "FAIL")
                  << " | canon=(" << r.top_canon << "," << r.bot_canon << ")"
                  << " | " << std::fixed << std::setprecision(2) << r.elapsed_sec << "s"
                  << std::endl;
    }
    return all_ok;
}

int main(int argc, char** argv) {
    Options opts;
    opts.build_threads = std::min(10, omp_get_max_threads());
    bool do_verify = false;
    std::vector<std::string> pos;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify") {
            do_verify = true;
        } else if (a == "--no-ckpt") {
            opts.use_ckpt = false;
        } else if (a == "--threads" && i + 1 < argc) {
            opts.build_threads = std::max(1, std::stoi(argv[++i]));
        } else if (a == "--disk-threshold-mb" && i + 1 < argc) {
            opts.disk_threshold_mb = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (a == "--max-disk-gb" && i + 1 < argc) {
            opts.max_disk_gb = std::stod(argv[++i]);
        } else if (a == "--passes" && i + 1 < argc) {
            opts.passes_override = std::stoi(argv[++i]);
        } else if (a == "--max-seconds" && i + 1 < argc) {
            opts.max_seconds = std::stod(argv[++i]);
        } else if (a == "--work-dir" && i + 1 < argc) {
            opts.work_dir = argv[++i];
        } else if (a == "--checkpoint-dir" && i + 1 < argc) {
            opts.checkpoint_dir = argv[++i];
            if (opts.checkpoint_dir.empty() || opts.checkpoint_dir == "none") opts.use_ckpt = false;
        } else {
            pos.push_back(a);
        }
    }

    if (do_verify) {
        return run_verify(opts) ? 0 : 1;
    }

    if (pos.size() < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " [--verify] [--no-ckpt] [--threads T] [--disk-threshold-mb MB] [--max-disk-gb GB]"
                  << " [--passes G] [--max-seconds S] [--work-dir DIR] [--checkpoint-dir DIR] <k> <n> [h1]\n";
        return 1;
    }

    int k = std::stoi(pos[0]);
    int n = std::stoi(pos[1]);
    int h1 = (pos.size() >= 3) ? std::stoi(pos[2]) : (n / 2);

    auto r = solve_case(k, n, h1, opts, true);
    std::cout << "RESULT k=" << k << " n=" << n
              << " split=" << h1 << "+" << (n - h1)
              << " ans=" << to_str(r.ans)
              << " sec=" << std::fixed << std::setprecision(3) << r.elapsed_sec
              << " top_canon=" << r.top_canon
              << " bot_canon=" << r.bot_canon
              << std::endl;
    return 0;
}
