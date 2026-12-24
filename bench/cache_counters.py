#!/usr/bin/env python3
"""Compare the cost model's traffic with the cache-miss counters of a real CPU.

Runs the kernels of cache_sim.py under `perf stat` on Linux. The cache sizes come
from sysfs. Each kernel runs in a small driver, once with and once without calling
the kernel; the difference is the kernel's own refills. Unlike the simulation, the
counters include what the hardware prefetches.

Needs gcc, perf and readable counters (sysctl kernel.perf_event_paranoid=-1).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cache_sim import ORDERS, TILES
from run_bench import TILED_PIPELINE, predicted_bytes, spearman
from build_kernel import CLANG, REPO_ROOT, build_kernel
from tileflow_ir import matmul_source, schedule_attr

WORK = REPO_ROOT / "results" / "raw" / "counters"
# Refills of the first and second cache, and reads that missed the shared last level.
EVENTS = {"l1": "l1d_cache_refill", "l2": "l2d_cache_refill", "memory": "ll_cache_miss_rd"}


def size_bytes(text: str) -> int:
    units = {"K": 1 << 10, "M": 1 << 20}
    text = text.strip()
    return int(text[:-1]) * units[text[-1]] if text[-1] in units else int(text)


def machine() -> dict:
    """The data caches of CPU 0, in the format of bench/machine.json."""
    levels = []
    for index in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        read = lambda name: (index / name).read_text().strip()  # noqa: E731
        if read("type") == "Instruction":
            continue
        levels.append(
            {
                "name": f"L{read('level')}",
                "capacity_bytes": size_bytes(read("size")),
                "line_bytes": int(read("coherency_line_size")),
                "ways": int(read("ways_of_associativity")),
            }
        )
    memory = {"name": "DRAM", "capacity_bytes": 1 << 34, "line_bytes": levels[0]["line_bytes"]}
    return {
        "name": f"Linux {platform.machine()}, CPU 0",
        "levels": [*levels, memory],
        "scratchpad_bytes": levels[0]["capacity_bytes"],
        "vector_width_bytes": 16,
    }


def count(binary: Path, calls: int, evict: int, n: int) -> dict[str, float]:
    argv = ["taskset", "-c", "1", "perf", "stat", "-x", ",", "-e", ",".join(EVENTS.values()), "--",
            str(binary), str(calls), str(evict), "2", *[str(n)] * 4]
    done = subprocess.run(argv, capture_output=True, text=True, check=True)
    counts = {}
    for line in done.stderr.splitlines():
        fields = line.split(",")
        if len(fields) > 4 and fields[0].isdigit():
            if float(fields[4]) < 99.9:
                raise RuntimeError(f"counters were shared: {line}")
            counts[fields[2].split(":")[0]] = float(fields[0])
    missing = set(EVENTS.values()) - set(counts)
    if missing:
        raise RuntimeError(f"not counted on this CPU: {missing}\n{done.stderr}")
    return counts


def measure(n: int, tiles: tuple, order: tuple, info: dict, info_file: Path, reps: int) -> dict:
    name = "hw_" + "_".join(map(str, (n, *tiles, *order)))
    source = matmul_source(n, n, n, schedule_attr(tiles, order, []), function=name)
    ll = build_kernel(source, TILED_PIPELINE, name, tag=name).source_path.with_suffix(".ll")
    binary = WORK / name
    subprocess.run([CLANG, "-O3", "-c", str(ll), "-o", f"{binary}.o"], check=True, capture_output=True)
    subprocess.run(["gcc", "-O2", f"-DKERNEL=_mlir_ciface_{name}", str(REPO_ROOT / "bench" / "traffic_driver.c"),
                    f"{binary}.o", "-lm", "-o", str(binary)], check=True)
    line = info["levels"][0]["line_bytes"]
    evict = 4 * info["levels"][-2]["capacity_bytes"]
    with_kernel = [count(binary, 1, evict, n) for _ in range(reps)]
    without = [count(binary, 0, evict, n) for _ in range(reps)]
    record = {
        "n": n,
        "tiles": list(tiles),
        "order": list(order),
        "model_bytes": dict(zip(EVENTS, predicted_bytes(source, info_file))),
        "measured_bytes": {
            key: round(line * (statistics.median(r[event] for r in with_kernel)
                               - statistics.median(r[event] for r in without)))
            for key, event in EVENTS.items()
        },
    }
    print(json.dumps(record), flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=sorted(TILES))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "cache_counters.json")
    options = parser.parse_args()
    if platform.system() != "Linux" or not shutil.which("perf"):
        parser.error("needs Linux with perf")

    WORK.mkdir(parents=True, exist_ok=True)
    info = machine()
    info_file = WORK / "machine.json"
    info_file.write_text(json.dumps(info))
    records = [
        measure(n, tiles, order, info, info_file, options.reps)
        for n in options.sizes
        for tiles in TILES[n]
        for order in ORDERS
        if len(set(tiles)) > 1 or tiles[0] < n or order == ORDERS[0]
    ]
    summary = {}
    for n in options.sizes:
        rows = [r for r in records if r["n"] == n]
        summary[str(n)] = {"schedules": len(rows)}
        for key in EVENTS:
            model = [r["model_bytes"][key] for r in rows]
            real = [r["measured_bytes"][key] for r in rows]
            summary[str(n)][key] = {
                "spearman": round(spearman(model, real), 3),
                "median_ratio_model_to_measured": round(
                    statistics.median(m / max(1, s) for m, s in zip(model, real)), 2),
                "measured_min_max": [min(real), max(real)],
            }
    result = {"source": "perf stat hardware counters", "events": EVENTS, "machine": info,
              "kernel": platform.release(), "summary": summary, "schedules": records}
    options.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
