# CPU benchmarks

Machine: macOS-27.2.1-arm64-arm-64bit-Mach-O / arm

| shape | variant | median ms | p10 ms | p90 ms | GFLOP/s | speedup | predicted DRAM bytes (model) |
|---|---|---:|---:|---:|---:|---:|---:|
| matmul_256 | untiled | 10.619 | 10.596 | 10.792 | 3.16 | 1.00x | 786432 |
| matmul_256 | tiled_fused | 8.380 | 8.369 | 8.431 | 4.00 | 1.27x | 786432 |
| matmul_256 | tiled_fused_promoted_vectorized | 7.624 | 7.616 | 7.686 | 4.40 | 1.39x | 786432 |
| matmul_1024 | untiled | 1000.148 | 994.798 | 1007.236 | 2.15 | 1.00x | 12582912 |
| matmul_1024 | tiled_fused | 76.981 | 76.687 | 77.707 | 27.90 | 12.99x | 12582912 |
| matmul_1024 | tiled_fused_promoted_vectorized | 71.952 | 71.611 | 72.414 | 29.85 | 13.90x | 12582912 |
| matmul_nondivisible | untiled | 8.088 | 8.066 | 8.168 | 4.21 | 1.00x | 1067904 |
| matmul_nondivisible | tiled_fused | 3.953 | 3.944 | 4.008 | 8.60 | 2.05x | 1067904 |
| matmul_nondivisible | tiled_fused_promoted_vectorized | 3.955 | 3.943 | 4.018 | 8.60 | 2.04x | 1067904 |
| attention_seq128 | untiled | 0.950 | 0.946 | 0.961 | 4.50 | 1.00x | 196608 |
| attention_seq128 | tiled_fused | 0.704 | 0.676 | 0.726 | 6.08 | 1.35x | 196608 |
| attention_seq128 | tiled_fused_promoted_vectorized | 0.708 | 0.681 | 0.747 | 6.04 | 1.34x | 196608 |
| attention_seq512 | untiled | 18.049 | 17.993 | 18.116 | 3.79 | 1.00x | 1572864 |
| attention_seq512 | tiled_fused | 10.917 | 10.819 | 11.943 | 6.27 | 1.65x | 1572864 |
| attention_seq512 | tiled_fused_promoted_vectorized | 10.926 | 10.803 | 11.188 | 6.26 | 1.65x | 1572864 |

`predicted DRAM bytes` is produced by the analytical cost model;
runtime columns are measured with `time.perf_counter` (median of 20).
Vectorization applies to elementwise linalg generics only; matmul
vectorization was intentionally skipped for these tile sizes.
