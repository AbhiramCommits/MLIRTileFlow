# MLIR-TileFlow

MLIR-TileFlow is an MLIR dialect for tiled tensor operations (matrix multiply, row softmax, attention) and a
staged lowering to LLVM. It has passes for tiling, producer fusion and scratchpad promotion, and a cost model
that ranks tile sizes by the bytes they move through the caches, without compiling them.

Measured on an Apple M3 with macOS and LLVM 23.1, cache counters on an ARM Neoverse-N2 with Linux. No GPU was used.

![CI](https://github.com/AbhiramCommits/MLIRTileFlow/actions/workflows/ci.yml/badge.svg)

```
tileflow dialect (tensors, schedule attribute)
   | -tileflow-to-linalg
linalg on tensors, tagged with the schedule
   | -tileflow-apply-schedule      tile, fuse producers, bufferize, promote
scf.for on memrefs                 (scf.forall -> gpu.launch -> NVVM for target = "gpu")
   | -tileflow-to-loops
scf / vector loops
   | -tileflow-to-llvm
LLVM dialect -> mlir-translate -> clang -> called from Python through ctypes
```

## Dialect and passes

| Operation | Syntax | Semantics |
|---|---|---|
| `tileflow.matmul` | `%c = tileflow.matmul %a, %b {transpose_a, transpose_b, schedule}` | rank-2 f32/f16 matmul; iteration space `(M, N, K)` |
| `tileflow.softmax_row` | `%y = tileflow.softmax_row %x {axis = 1, schedule}` | stable row softmax on a rank-2 tensor; iteration space `(rows, cols)` |
| `tileflow.attention` | `%o = tileflow.attention %q, %k, %v {scale, causal, schedule}` | `softmax(QK^T * scale [+ mask]) V` on `[heads, seq, head_dim]`; iteration space `(heads, seq_q, seq_k, head_dim)` |
| `tileflow.schedule_region` | `tileflow.schedule_region #tileflow.schedule<...> { ... }` | groups a body under one schedule; nested regions are collapsed |
| `tileflow.yield` | `tileflow.yield %v : type` | terminator for `schedule_region` |


A schedule is an attribute on the operation:

```mlir
#tileflow.schedule<tiles = [32, 32, 64], order = [0, 1, 2], unroll = 2, promote = ["A", "B"], target = "cpu">
```

| Pass | Options | What it does |
|---|---|---|
| `-tileflow-to-linalg` | | lowers tileflow ops to linalg and tags produced ops with `tileflow.schedule` |
| `-tileflow-apply-schedule` | `tile-sizes`, `order`, `fuse`, `promote`, `space` | consumes schedules; tiles, fuses producers, bufferizes, promotes tiles |
| `-tileflow-to-loops` | `vectorize`, `unroll` | bufferizes if needed, vectorizes elementwise generics, lowers linalg to loops |
| `-tileflow-to-llvm` | | lowers everything down to the LLVM dialect |
| `-tileflow-tile-for-locality` | `tile-sizes`, `order` | standalone tiling of scheduled linalg ops, including boundary tiles |
| `-tileflow-fuse-producers` | | fuses producer slices into tiled loop nests and removes full-size temporaries |
| `-tileflow-promote-to-scratchpad` | `space`, `operands` | copies operand tiles into `memref.alloca` or `gpu.alloc` (space 3), with copy-in/copy-out |
| `-tileflow-locality-report` | `machine` | evaluates schedules and prints the cost model as JSON |
| `-tileflow-lower` | `stop-after` | composite CPU pipeline: `linalg`, `schedule`, `loops`, `llvm` |
| `-tileflow-lower-to-gpu` | `tile-sizes`, `stop-after` | `forall` -> `gpu` -> `nvvm` GPU branch |

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) shows the IR after every stage.

## Results

### Predicted traffic against a cache simulation

macOS gives no access to cache-miss counters, so `bench/cache_sim.py` runs the compiled kernels under
Cachegrind, which simulates the caches on their real memory accesses (64 KB and 4 MB, no prefetching). These are
simulated misses, not hardware counts ([`results/dram_traffic.json`](results/dram_traffic.json)).

| matmul | schedules | rank correlation, old model | new model | predicted / simulated bytes, old | new |
|---|---:|---:|---:|---:|---:|
| 512³, fits the cache | 15 | 0.23 | all equal | 5.99 | 1.00 |
| 768³ | 15 | -0.44 | 0.70 | 4.64 | 0.81 |
| 1024³ | 17 | 0.84 | 0.96 | 2.09 | 0.92 |

The old model charged every tile for loading its data again, even when everything fitted in the cache. The new
one walks the loop nest outwards and reloads data only when one iteration no longer fits. It also counts rows a
power of two apart, which compete for the same cache sets. It was written before the 768 and 1024 simulations were
looked at. The ratios are medians.

### Predicted L1 traffic against hardware counters

`bench/cache_counters.py` counts L1 refills with `perf` on GitHub's ARM machine (Neoverse-N2, 64 KB L1)
([`results/cache_counters.json`](results/cache_counters.json)).

| matmul | schedules | predicted / measured bytes, median | within 10% | lowest and highest |
|---|---:|---:|---:|---:|
| 512³ | 15 | 1.07 | 13 | 0.32, 1.07 |
| 768³ | 15 | 1.06 | 13 | 0.77, 1.52 |
| 1024³ | 17 | 1.07 | 15 | 1.06, 6.83 |

The six schedules outside 10% are the ones with the smallest tiles (32³ and 48³), which are also the ones that move
the least data. At 1024³ the model expects the 32³ tiles to miss on nearly every step because their rows compete for
the same cache sets; the CPU moved 6.8 times less. In the other schedules nearly every step down a column misses,
which is the easier case to predict.

### Run time

Median of 20 single-threaded runs, with the schedule chosen by `tileflow-tune`
([`results/bench_cpu.csv`](results/bench_cpu.csv)).

| kernel | untiled | tiled and fused | also promoted | speedup |
|---|---:|---:|---:|---:|
| matmul 256³ | 10.6 ms | 8.4 ms | 7.6 ms | 1.4x |
| matmul 1024³ | 1,000 ms | 77.0 ms | 72.0 ms | 13.9x |
| matmul 513x257x129 | 8.1 ms | 4.0 ms | 4.0 ms | 2.0x |
| attention, 128 tokens | 0.95 ms | 0.70 ms | 0.71 ms | 1.3x |
| attention, 512 tokens | 18.0 ms | 10.9 ms | 10.9 ms | 1.7x |

**The 13.9x is not a cache effect.** LLVM unrolls and vectorizes the innermost loop completely only when the K tile
is 32 or less ([`results/cache_or_codegen.json`](results/cache_or_codegen.json), 1024³):

| | K not tiled | K tile 64 | K tile 32 |
|---|---:|---:|---:|
| M and N not tiled | 994 ms | 946 ms | **71 ms** |
| M and N tiles of 32 | 991 ms | 935 ms | 81 ms |

The cost model counts bytes and knows nothing about this. Among 8 tilings of a 512³ matmul it prefers 64³, which is
6.6x slower than the fastest (32³); its rank correlation with run time is 0.55 there and -0.04 among 9 tilings of
1024³ ([`results/model_vs_measured.json`](results/model_vs_measured.json)). That the tuner picked a K tile of 32 for
1024³ is luck.

### Correctness

Compiled kernels against PyTorch (`results/numerics.json`), largest difference over the three variants:

| case | max abs error | max relative error |
|---|---:|---:|
| matmul 256x256x256 | 1.431e-06 | 6.918e-03 |
| matmul 1024x1024x1024 | 3.338e-06 | 5.538e-02 |
| matmul 513x257x129 (non-divisible) | 7.153e-07 | 4.362e-03 |
| attention seq=128, head_dim=64 | 1.192e-07 | 8.198e-04 |
| attention seq=128 causal | 1.788e-07 | 2.085e-03 |
| attention seq=512, head_dim=64 | 9.406e-08 | 8.314e-03 |
| attention seq=512 causal | 1.192e-07 | 2.270e-03 |

Relative errors are largest for elements near zero.

## Validated and not validated

- Validated: 16 lit tests of the dialect, every lowering stage and the cost model; 7 numerical tests against
  PyTorch, all on macOS and on Linux.
- Compiled but never run: the GPU path. A test checks the generated NVVM code.
- Checked against hardware counters: L1 traffic only. The ARM machine exposes no L2 or memory events, so predicted
  DRAM traffic is checked only against the simulation.

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install lit pytest numpy torch
MLIR_DIR=$(./scripts/bootstrap.sh | sed -n 's/^MLIR_DIR=//p')      # finds LLVM/MLIR 23
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR="$MLIR_DIR"
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/bin/tileflow-opt -tileflow-lower='stop-after=loops' input.mlir     # linalg, schedule, loops or llvm
./build/bin/tileflow-tune bench/matmul_1024.mlir --machine bench/machine.json
.venv/bin/python bench/run_bench.py      # run times
.venv/bin/python bench/cache_sim.py      # needs valgrind and gcc, or Docker
.venv/bin/python bench/cache_counters.py # Linux with perf and an ARM CPU
```

## Limitations

- Static shapes, f32 and f16 only. Attention is dense, with an optional causal mask.
- The matmul itself is not vectorized by the passes; that is left to LLVM.
- The cost model ignores instructions, vectorization, prefetching, bandwidth and write-backs. The number of cache
  ways in `bench/machine.json` is assumed, because macOS does not report it.
- The attention softmax is not fused completely into the tile loop.

## What I learned

- A traffic model needs a reference. Mine was ranked against run time, correlated at -0.88, and I blamed code
  generation. Simulating the cache showed that the model itself was wrong too.
- Data that already fits in the cache is loaded once, whatever the tiles. Counting per tile hid that.
- A big speedup deserves a control. Tiling only K gave the whole gain, so the loop my compiler could unroll
  mattered and the cache blocking did not.
- Apple reports the cache sizes of the efficiency cores under the plain names. The performance cores have twice
  the L1 and four times the L2, so my machine description was for the wrong core.

MIT license.
