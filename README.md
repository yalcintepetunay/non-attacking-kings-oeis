# Non-Attacking Kings per Row and Column (`OEIS A389770` & `A387098`)

High-performance C++17 OpenMP Meet-in-the-Middle solvers for counting the number of ways $T(n, k)$ to place $k$ mutually non-attacking kings in every row and every column of an $n \times n$ chessboard.

- **Author:** Tunay Yalçıntepe
- **Related OEIS sequences:** [A387098](https://oeis.org/A387098) (triangle $T(n, k)$), [A389766](https://oeis.org/A389766) ($k=2$), [A389770](https://oeis.org/A389770) ($k=3$), [A002464](https://oeis.org/A002464) ($k=1$, Hertzsprung's problem)

---

## New Cross-Verified Terms

Every term below was independently cross-verified using two distinct Meet-in-the-Middle row splits $h_1 + h_2 = n$:

| Term $T(n, k)$ | OEIS | Exact Value | Independent Splits | Wall Time (i7-13620H) |
| :--- | :--- | :--- | :--- | :---: |
| **`T(16, 3)`** | **`A389770(16)`** | **`96921604694445330`** | `8+8` & `7+9` | `168.2s` / `431.5s` |
| **`T(18, 4)`** | `A387098` | **`4129010487918`** | `9+9` & `8+10` *(+ SSD mode)* | `8.2s` / `14.0s` |
| **`T(21, 5)`** | `A387098` | **`457984200`** | `10+11` & `9+12` *(+ SSD mode)* | `0.52s` / `0.52s` |
| **`T(25, 6)`** | `A387098` | **`76158184844`** | `12+13` & `11+14` | `17.9s` / `14.5s` |
| **`T(29, 7)`** | `A387098` | **`16721903365608`** | `14+15` & `13+16` *(mirror + zero-shard SSD)* | `2457.3s` / `1765.2s`* |

*\*`13+16` split resumed cleanly from a binary row-10/16 checkpoint.*

The diagonal $T(4k+1, k)$ for $k = 1 \dots 7$ is now:
`14, 664, 42732, 3758020, 457984200, 76158184844, 16721903365608`.

---

## Method Summary

1. **Meet-in-the-Middle Row DP:** The $n \times n$ board is partitioned horizontally into top $h_1$ rows and bottom $h_2 = n - h_1$ rows. Each half tracks the column-count vector and the bottom/top boundary row mask; matching halves sum ways over complementary column vectors with non-attacking boundary rows (accumulated in 128-bit unsigned integers).
2. **Exact Single-Column & Adjacent-Column-Pair Feasibility Pruning:**
   - Across any $r$ remaining rows, a single column can hold at most $\lceil r/2 \rceil$ kings (reduced to $\lfloor r/2 \rfloor$ if blocked by the current row).
   - Across any $r$ remaining rows, any pair of adjacent columns $\{c, c+1\}$ can hold at most $\lceil r/2 \rceil$ kings combined (reduced by $1$ only when the current row places a king in $c$ or $c+1$).
   - For $n=16, k=3, H=8$, this reduces the middle-row state space by `~260×` (to `1,457,654` unique column states).
3. **Horizontal Mirror Symmetry (`solver_opt.cpp`):** Collapses left-right mirrored row masks into canonical representatives (`~2×` smaller RAM, disk, and runtime) with exact handling of palindromic rows and dynamic on-the-fly expansion during the join phase.
4. **Zero-Shard Multi-Pass External Streaming (`solver_opt.cpp`):** When state tables exceed RAM threshold, transitions are computed in lock-free contiguous target-row slices and coalesced directly into the next sequential file, avoiding massive raw shard files.
5. **External Hash-Bucketed Join:** Splits complementary column vectors across 32 hash buckets so arbitrarily large halves join cleanly inside laptop RAM.

---

## Verification Against Published OEIS Terms

All previously published reference terms match exactly:
- **`A389766` ($k=2$, $n=8 \dots 16$):** `2, 664, 146510, 31197434, 6798881226, 1567979086356, 390673279156006, 106280659533411296, 31714093249071901942` — **9/9 PASS**
- **`A389770` ($k=3$, $n=12 \dots 15$):** `2, 42732, 596777194, 8095998115214` — **4/4 PASS**
- **`k=4`:** `T(16,4) = 2`, `T(17,4) = 3758020` (`8+9` and `7+10`) — **PASS**
- **`k=5, 6, 7`:** `T(20,5) = 2`, `T(24,6) = 2`, `T(28,7) = 2` — **PASS**

---

## Files

- `solver.cpp` — Compact C++17 OpenMP solver used for `A389766(8..16)` and `A389770(12..16)` (8-byte states with strict `u32` overflow checks).
- `solver_opt.cpp` — Generalized multi-$k$ ($1 \le k \le 7$, $n \le 42$) solver with horizontal mirror symmetry, zero-shard multi-pass SSD streaming, binary checkpointing, and built-in `--verify` suite.

## Build & Reproduce

```bash
# Compact solver (k=2,3 up to n=16)
g++ -std=c++17 -O3 -march=native -fopenmp -o solver solver.cpp
./solver 3 16 8    # symmetric 8+8 split -> 96921604694445330
./solver 3 16 7    # asymmetric 7+9 split -> 96921604694445330

# Generalized mirror + SSD streaming solver (1 <= k <= 7, n <= 42)
mkdir -p work checkpoints
g++ -std=c++17 -O3 -march=native -fopenmp -o solver_opt solver_opt.cpp
./solver_opt --verify
./solver_opt 4 18 9
./solver_opt 5 21 10
./solver_opt 6 25 12
./solver_opt 7 29 14 --threads 10 --disk-threshold-mb 700 --max-disk-gb 18.0
```
