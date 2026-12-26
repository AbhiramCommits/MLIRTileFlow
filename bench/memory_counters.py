#!/usr/bin/env python3
"""Compare the cost model with the memory controller of an Intel Xeon server.

The memory controller counts every 64-byte line it reads and writes (uncore_imc CAS
counts), whoever asked for it, so this covers prefetching. The counters see the whole
socket: the script subtracts a run of the same program without the kernel, and the idle
traffic for the extra time. L1 and L2 fills come from the core counters.

Two settings can be changed for a run:
  --l3-ways N        leave N ways of the last-level cache, through resctrl
  --no-prefetch      switch the four hardware prefetchers off, through MSR 0x1A4

Needs root, a bare-metal Xeon, gcc, perf, numactl, and msr-tools for --no-prefetch.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cache_counters import machine
from cache_sim import ORDERS, TILES
from run_bench import TILED_PIPELINE, predicted_bytes, spearman
from build_kernel import CLANG, REPO_ROOT, build_kernel
from tileflow_ir import matmul_source, schedule_attr

WORK = REPO_ROOT / "results" / "raw" / "memory"
SIZES = TILES | {2048: [(2048,) * 3, (512,) * 3, (256,) * 3, (128,) * 3, (64,) * 3, (32,) * 3, (64, 64, 256), (256, 64, 64)]}
CPU = 1
LINE = 64
EVENTS = {
    "dram_read": "uncore_imc/event=0x04,umask=0x03/",
    "dram_write": "uncore_imc/event=0x04,umask=0x0c/",
    "l1": "cpu/event=0x51,umask=0x01/",  # L1D.REPLACEMENT
    "l2": "cpu/event=0xf1,umask=0x1f/",  # L2_LINES_IN.ALL
}
RESCTRL = Path("/sys/fs/resctrl")
PREFETCH_MSR = "0x1a4"


@contextlib.contextmanager
def l3_ways(ways: int | None):
    if not ways:
        yield
        return
    if not (RESCTRL / "schemata").exists():
        subprocess.run(["mount", "-t", "resctrl", "resctrl", str(RESCTRL)], check=True)
    before = (RESCTRL / "schemata").read_text()
    (RESCTRL / "schemata").write_text(f"L3:0={(1 << ways) - 1:x}\n")
    try:
        yield
    finally:
        (RESCTRL / "schemata").write_text(next(s for s in before.splitlines() if "L3:" in s).strip() + "\n")


@contextlib.contextmanager
def prefetchers(enabled: bool):
    if enabled:
        yield
        return
    subprocess.run(["modprobe", "msr"], check=True)
    before = subprocess.run(["rdmsr", "-p", str(CPU), PREFETCH_MSR], check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(["wrmsr", "-a", PREFETCH_MSR, "0xf"], check=True)
    try:
        yield
    finally:
        subprocess.run(["wrmsr", "-a", PREFETCH_MSR, f"0x{before}"], check=True)


def parse(text: str) -> dict:
    """Totals of socket 0 from `perf stat -x, --per-socket`."""
    totals = dict.fromkeys(EVENTS, 0.0)
    seen = set()
    for line in text.splitlines():
        if not line.startswith("S0,"):
            continue
        fields = line.split(",")
        name = next((k for k, e in EVENTS.items() if e.split("/")[1] in line), None)
        if name is None:
            continue
        totals[name] += float(fields[2])  # "<not counted>" must fail
        seen.add(name)
    if seen != set(EVENTS):
        raise RuntimeError(f"not counted: {set(EVENTS) - seen}\n{text}")
    return totals


def count(argv: list[str]) -> dict:
    events = [part for event in EVENTS.values() for part in ("-e", event)]
    start = time.perf_counter()
    done = subprocess.run(["perf", "stat", "-a", "--per-socket", "-x", ",", *events, "--", *argv],
                          capture_output=True, text=True, check=True)
    return parse(done.stderr) | {"seconds": time.perf_counter() - start}


def idle_rate(seconds: float = 3) -> dict:
    found = count(["sleep", str(seconds)])
    return {k: found[k] / found["seconds"] for k in EVENTS}


def measure(n: int, tiles: tuple, order: tuple, info: dict, info_file: Path, evict: int, reps: int) -> dict:
    name = "mem_" + "_".join(map(str, (n, *tiles, *order)))
    source = matmul_source(n, n, n, schedule_attr(tiles, order, []), function=name)
    binary = WORK / name
    if not binary.exists():
        ll = build_kernel(source, TILED_PIPELINE, name, tag=name).source_path.with_suffix(".ll")
        subprocess.run([CLANG, "-O3", "-fPIC", "-c", str(ll), "-o", f"{binary}.o"], check=True, capture_output=True)
        subprocess.run(["gcc", "-O2", f"-DKERNEL=_mlir_ciface_{name}", str(REPO_ROOT / "bench" / "traffic_driver.c"),
                        f"{binary}.o", "-lm", "-o", str(binary)], check=True)
    run = ["numactl", f"--physcpubind={CPU}", "--membind=0", str(binary)]
    args = [str(evict), "2", *[str(n)] * 4]
    idle = idle_rate(1)
    samples = []
    for _ in range(reps):
        without, with_kernel = count([*run, "0", *args]), count([*run, "1", *args])
        extra = with_kernel["seconds"] - without["seconds"]
        samples.append({k: LINE * (with_kernel[k] - without[k] - idle[k] * extra) for k in EVENTS} | {"seconds": extra})
    middle = {k: statistics.median(s[k] for s in samples) for k in samples[0]}
    model = predicted_bytes(source, info_file)
    record = {
        "n": n, "tiles": list(tiles), "order": list(order),
        "model_l1_bytes": model[0], "measured_l1_bytes": round(middle["l1"]),
        "model_l2_bytes": model[1], "measured_l2_bytes": round(middle["l2"]),
        "model_dram_bytes": model[-1],
        "measured_dram_read_bytes": round(middle["dram_read"]),
        "measured_dram_write_bytes": round(middle["dram_write"]),
        "dram_read_spread": round((max(s["dram_read"] for s in samples) - min(s["dram_read"] for s in samples))
                                  / max(middle["dram_read"], 1), 3),
        "idle_read_bytes_per_second": round(LINE * idle["dram_read"]),
        "kernel_seconds": round(middle["seconds"], 3),
    }
    print(json.dumps(record), flush=True)
    return record


def summarize(rows: list[dict]) -> dict:
    result = {"schedules": len(rows)}
    for level, measured in (("l1", "measured_l1_bytes"), ("l2", "measured_l2_bytes"), ("dram", "measured_dram_read_bytes")):
        model, real = [r[f"model_{level}_bytes"] for r in rows], [max(r[measured], 1) for r in rows]
        ratios = [m / r for m, r in zip(model, real)]
        pick = min(range(len(rows)), key=model.__getitem__)
        result[level] = {
            # Without real differences between the schedules there is nothing to rank.
            "spearman": round(spearman(model, real), 3) if len(set(model)) > 1 and max(real) > 1.05 * min(real) else None,
            "median_ratio_model_to_measured": round(statistics.median(ratios), 2),
            "lowest_ratio": round(min(ratios), 2), "highest_ratio": round(max(ratios), 2),
            "model_pick_traffic_over_best": round(real[pick] / min(real), 2),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[768, 1024], choices=sorted(SIZES))
    parser.add_argument("--l3-ways", type=int)
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if os.geteuid():
        parser.error("needs root")

    WORK.mkdir(parents=True, exist_ok=True)
    info = machine()
    last = info["levels"][-2]
    evict = 4 * last["capacity_bytes"]
    if options.l3_ways:
        last["capacity_bytes"] = last["capacity_bytes"] // last["ways"] * options.l3_ways
        last["ways"] = options.l3_ways
    info_file = WORK / f"machine_{options.l3_ways or 'all'}.json"
    info_file.write_text(json.dumps(info))
    with l3_ways(options.l3_ways), prefetchers(not options.no_prefetch):
        records = [
            measure(n, tiles, order, info, info_file, evict, options.reps)
            for n in options.sizes for tiles in SIZES[n] for order in ORDERS
            if len(set(tiles)) > 1 or tiles[0] < n or order == ORDERS[0]
        ]
    cpu = next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name"))
    result = {
        "source": "memory controller and core hardware counters", "cpu": cpu, "machine": info,
        "prefetchers": not options.no_prefetch, "reps": options.reps, "events": EVENTS,
        "summary": {str(n): summarize([r for r in records if r["n"] == n]) for n in options.sizes},
        "schedules": records,
    }
    options.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
