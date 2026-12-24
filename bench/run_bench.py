#!/usr/bin/env python3
"""CPU benchmarks: tiled, fused, promoted and vectorized variants vs untiled."""

from __future__ import annotations

import csv
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from build_kernel import REPO_ROOT, TILEFLOW_OPT, build_kernel
from tileflow_ir import (
    MACHINE,
    attention_flops,
    attention_source,
    baseline_schedule,
    matmul_flops,
    matmul_source,
    schedule_attr,
    tune_schedule,
)

RESULTS = REPO_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

BASELINE_PIPELINE = "-tileflow-to-linalg -tileflow-to-loops"
TILED_PIPELINE = (
    "-tileflow-to-linalg -tileflow-apply-schedule='fuse=true promote=false' "
    "-tileflow-to-loops"
)
PROMOTED_PIPELINE = (
    "-tileflow-to-linalg -tileflow-apply-schedule='fuse=true promote=true' "
    "-tileflow-to-loops='vectorize=true'"
)

REPS = 20
WARMUP = 3


@lru_cache(maxsize=None)
def tuned(kind: str, shape: tuple, promote: bool):
    if kind == "matmul":
        m, n, k = shape
        source = matmul_source(m, n, k)
    else:
        heads, seq, dim = shape
        source = attention_source(heads, seq, dim, 1.0 / math.sqrt(dim), True)
    return tune_schedule(source, kind, promote)


def predicted_bytes(source: str, machine: Path = MACHINE) -> list[int]:
    """The model's traffic into each cache level; the last entry is from DRAM."""
    completed = subprocess.run(
        [TILEFLOW_OPT, f"-tileflow-locality-report=machine={machine}", "-o", "/dev/null"],
        input=source,
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(completed.stdout.splitlines()[0])
    op = report["ops"][0]
    caches = len(report["levels"]) - 1
    return [int(value) for value in op["bytes_per_level"][:caches]]


def predicted_dram(source: str, machine: Path = MACHINE) -> int:
    return predicted_bytes(source, machine)[-1]


def benchmark(kernel, inputs, reps: int = REPS) -> tuple[float, float, float]:
    for _ in range(WARMUP):
        kernel(*inputs)
    timings = []
    for _ in range(reps):
        start = time.perf_counter()
        kernel(*inputs)
        timings.append((time.perf_counter() - start) * 1e3)
    return (
        float(np.median(timings)),
        float(np.percentile(timings, 10)),
        float(np.percentile(timings, 90)),
    )


def build_variant(name: str, kind: str, shape: tuple, variant: str):
    if kind == "matmul":
        m, n, k = shape
        tiles, order, _ = tuned(kind, shape, False)
        promoted_tiles, promoted_order, promote = tuned(kind, shape, True)
        if variant == "untiled":
            source = matmul_source(
                m, n, k, baseline_schedule([m, n, k]), function=f"{name}_untiled"
            )
            pipeline = BASELINE_PIPELINE
            function = f"{name}_untiled"
            flops = matmul_flops(m, n, k)
        elif variant == "tiled_fused":
            source = matmul_source(
                m, n, k, schedule_attr(tiles, order, []), function=f"{name}_tiled"
            )
            pipeline = TILED_PIPELINE
            function = f"{name}_tiled"
            flops = matmul_flops(m, n, k)
        else:
            source = matmul_source(
                m, n, k, schedule_attr(promoted_tiles, promoted_order, promote),
                function=f"{name}_promoted",
            )
            pipeline = PROMOTED_PIPELINE
            function = f"{name}_promoted"
            flops = matmul_flops(m, n, k)
        inputs = (
            np.random.default_rng(0).standard_normal((m, k), dtype=np.float32) * 0.25,
            np.random.default_rng(1).standard_normal((k, n), dtype=np.float32) * 0.25,
        )
    else:
        heads, seq, dim = shape
        scale = 1.0 / math.sqrt(dim)
        tiles, order, _ = tuned(kind, shape, False)
        promoted_tiles, promoted_order, promote = tuned(kind, shape, True)
        if variant == "untiled":
            source = attention_source(
                heads, seq, dim, scale, True,
                baseline_schedule([heads, seq, seq, dim]),
                function=f"{name}_untiled",
            )
            pipeline = BASELINE_PIPELINE
            function = f"{name}_untiled"
        elif variant == "tiled_fused":
            source = attention_source(
                heads, seq, dim, scale, True, schedule_attr(tiles, order, []),
                function=f"{name}_tiled",
            )
            pipeline = TILED_PIPELINE
            function = f"{name}_tiled"
        else:
            source = attention_source(
                heads, seq, dim, scale, True,
                schedule_attr(promoted_tiles, promoted_order, promote),
                function=f"{name}_promoted",
            )
            pipeline = PROMOTED_PIPELINE
            function = f"{name}_promoted"
        flops = attention_flops(heads, seq, dim)
        rng = np.random.default_rng(2)
        inputs = tuple(
            rng.standard_normal((heads, seq, dim), dtype=np.float32) * 0.5
            for _ in range(3)
        )

    kernel = build_kernel(source, pipeline, function, tag=f"{name}_{variant}")
    return kernel, inputs, flops, predicted_dram(source)


def spearman(xs, ys) -> float:
    def ranks(values):
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        position = 0
        while position < len(order):
            end = position
            while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
                end += 1
            average = (position + end) / 2.0 + 1.0
            for index in range(position, end + 1):
                result[order[index]] = average
            position = end + 1
        return result

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mean_x, mean_y = statistics.mean(rx), statistics.mean(ry)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    denominator = math.sqrt(
        sum((a - mean_x) ** 2 for a in rx) * sum((b - mean_y) ** 2 for b in ry)
    )
    return numerator / denominator if denominator else 0.0


# Tilings of an n x n x n matmul that the model is compared on.
CANDIDATES = {
    512: [(512,) * 3, (256,) * 3, (128,) * 3, (64,) * 3, (32,) * 3,
          (64, 64, 256), (64, 256, 64), (256, 64, 64)],
    1024: [(1024,) * 3, (512,) * 3, (256,) * 3, (128,) * 3, (64,) * 3, (32,) * 3,
           (64, 64, 256), (64, 256, 64), (256, 64, 64)],
}


def model_vs_measured(sizes) -> dict:
    """Does the tuner's criterion, bytes moved over all levels, predict runtime?"""
    output = {"reps": 7, "sizes": {}}
    for n in sizes:
        rng = np.random.default_rng(10)
        a, b = (rng.standard_normal((n, n), dtype=np.float32) * 0.25 for _ in range(2))
        records = []
        for index, tiles in enumerate(CANDIDATES[n]):
            name = f"cand_{n}_{index}"
            source = matmul_source(n, n, n, schedule_attr(tiles, [0, 1, 2], []), function=name)
            kernel = build_kernel(source, TILED_PIPELINE, name, tag=name)
            levels = predicted_bytes(source)
            records.append(
                {
                    "tiles": list(tiles),
                    "predicted_bytes_per_level": levels,
                    "median_ms": benchmark(kernel, (a, b), reps=output["reps"])[0],
                }
            )
        pick = min(records, key=lambda r: sum(r["predicted_bytes_per_level"]))
        best = min(records, key=lambda r: r["median_ms"])
        output["sizes"][str(n)] = {
            "spearman_total_bytes_vs_runtime": round(
                spearman(
                    [sum(r["predicted_bytes_per_level"]) for r in records],
                    [r["median_ms"] for r in records],
                ),
                3,
            ),
            "model_pick": pick["tiles"],
            "fastest": best["tiles"],
            "model_pick_slowdown": round(pick["median_ms"] / best["median_ms"], 2),
            "candidates": records,
        }
    (RESULTS / "model_vs_measured.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


def cache_or_codegen(n: int = 1024) -> list[dict]:
    """Separate the two effects of tiling a matmul.

    LLVM unrolls and vectorizes the innermost loop only when the K tile is at most
    32, so tiling K changes the generated code as well as the cache behaviour.
    """
    rng = np.random.default_rng(10)
    a, b = (rng.standard_normal((n, n), dtype=np.float32) * 0.25 for _ in range(2))
    records = []
    for outer in (n, 32):
        for k in (n, 64, 32):
            name = f"split_{outer}_{k}"
            source = matmul_source(
                n, n, n, schedule_attr([outer, outer, k], [0, 1, 2], []), function=name
            )
            kernel = build_kernel(source, TILED_PIPELINE, name, tag=name)
            median = benchmark(kernel, (a, b), reps=5)[0]
            records.append({"tiles": [outer, outer, k], "median_ms": median})
            print(f"tiles {[outer, outer, k]}: {median:.1f} ms")
    (RESULTS / "cache_or_codegen.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def main() -> int:
    import os

    quick = os.environ.get("TILEFLOW_BENCH_QUICK") == "1"
    if quick:
        cases = [
            ("matmul_256", "matmul", (256, 256, 256)),
            ("attention_seq128", "attention", (1, 128, 64)),
        ]
    else:
        cases = [
            ("matmul_256", "matmul", (256, 256, 256)),
            ("matmul_1024", "matmul", (1024, 1024, 1024)),
            ("matmul_nondivisible", "matmul", (513, 257, 129)),
            ("attention_seq128", "attention", (1, 128, 64)),
            ("attention_seq512", "attention", (1, 512, 64)),
        ]
    variants = ["untiled", "tiled_fused", "tiled_fused_promoted_vectorized"]

    rows = []
    for name, kind, shape in cases:
        baseline_ms = None
        for variant in variants:
            kernel, inputs, flops, dram = build_variant(name, kind, shape, variant)
            median, p10, p90 = benchmark(kernel, inputs)
            if variant == "untiled":
                baseline_ms = median
            gflops = flops / (median * 1e-3) / 1e9
            speedup = (baseline_ms / median) if baseline_ms else 1.0
            rows.append(
                {
                    "shape": name,
                    "variant": variant,
                    "median_ms": median,
                    "p10_ms": p10,
                    "p90_ms": p90,
                    "gflops": gflops,
                    "speedup_vs_untiled": speedup,
                    "predicted_dram_bytes": dram,
                    "traffic_source": "model-estimated",
                }
            )
            print(
                f"{name:22s} {variant:38s} {median:9.3f} ms "
                f"{gflops:7.2f} GFLOP/s {speedup:5.2f}x dram={dram}"
            )

    with (RESULTS / "bench_cpu.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# CPU benchmarks",
        "",
        f"Machine: {platform.platform()} / {platform.processor()}",
        "",
        "| shape | variant | median ms | p10 ms | p90 ms | GFLOP/s | speedup | predicted DRAM bytes (model) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {shape} | {variant} | {median_ms:.3f} | {p10_ms:.3f} | {p90_ms:.3f} | "
            "{gflops:.2f} | {speedup_vs_untiled:.2f}x | {predicted_dram_bytes} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "`predicted DRAM bytes` is produced by the analytical cost model;",
            "runtime columns are measured with `time.perf_counter` (median of 20).",
            "Vectorization applies to elementwise linalg generics only; matmul",
            "vectorization was intentionally skipped for these tile sizes.",
            "",
        ]
    )
    (RESULTS / "bench_cpu.md").write_text("\n".join(lines))

    model = model_vs_measured([512] if quick else CANDIDATES)
    for n, size in model["sizes"].items():
        print(
            f"model vs runtime at {n}: spearman={size['spearman_total_bytes_vs_runtime']} "
            f"pick={size['model_pick']} fastest={size['fastest']} "
            f"slowdown={size['model_pick_slowdown']}"
        )
    if not quick:
        cache_or_codegen()
    return 0


if __name__ == "__main__":
    sys.exit(main())
