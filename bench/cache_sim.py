#!/usr/bin/env python3
"""Compare the cost model's DRAM traffic with a cache simulation of the real kernels.

Every kernel is compiled as for run_bench.py and executed under Cachegrind, which
simulates an L1 and a last-level cache of the sizes in bench/machine_small.json on the
program's actual memory accesses. Last-level misses times the line size are the
bytes fetched from DRAM. Cachegrind does not model prefetching or write-backs.

Needs valgrind and gcc, or Docker (it then builds bench/Dockerfile.cachegrind).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_kernel import CLANG, REPO_ROOT, build_kernel
from run_bench import CANDIDATES, TILED_PIPELINE, predicted_dram, spearman
from tileflow_ir import matmul_source, schedule_attr

WORK = REPO_ROOT / "results" / "raw" / "cachegrind"
IMAGE = "tileflow-cachegrind"
MACHINE_FILE = REPO_ROOT / "bench" / "machine_small.json"
MACHINE = json.loads(MACHINE_FILE.read_text())
L1, LL = MACHINE["levels"][0], MACHINE["levels"][1]

# 512 fits the simulated last-level cache, 768 and 1024 do not.
TILES = CANDIDATES | {
    768: [(768,) * 3, (384,) * 3, (192,) * 3, (96,) * 3, (48,) * 3,
          (96, 96, 384), (96, 384, 96), (384, 96, 96)],
}
ORDERS = [(0, 1, 2), (2, 0, 1)]


def linux(command: str) -> str:
    """Run a shell command in WORK on Linux with valgrind."""
    if shutil.which("valgrind"):
        argv = ["sh", "-c", command]
        cwd = WORK
    else:
        argv = ["docker", "run", "--rm", "-m", "1g", "-v", f"{WORK}:/work", "-w", "/work", IMAGE, "sh", "-c", command]
        cwd = None
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stdout + done.stderr)
    return done.stdout + done.stderr


def ll_misses(binary: str, calls: int, sizes: list[int]) -> tuple[int, int]:
    """(first-level, last-level) data misses of one run."""
    args = " ".join(map(str, [calls, 4 * LL["capacity_bytes"], 2, *sizes]))
    text = linux(
        "valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=/dev/null "
        f"--I1=65536,8,64 --D1={L1['capacity_bytes']},{L1['ways']},{L1['line_bytes']} "
        f"--LL={LL['capacity_bytes']},{LL['ways']},{LL['line_bytes']} ./{binary} {args}"
    )
    found = {}
    for name in ("D1", "LLd"):
        found[name] = int(re.search(rf"{name}\s+misses:\s+([\d,]+)", text).group(1).replace(",", ""))
    return found["D1"], found["LLd"]


def simulate(n: int, tiles: tuple, order: tuple) -> dict:
    name = "sim_" + "_".join(map(str, (n, *tiles, *order)))
    source = matmul_source(n, n, n, schedule_attr(tiles, order, []), function=name)
    kernel = build_kernel(source, TILED_PIPELINE, name, tag=name)
    ll = kernel.source_path.with_suffix(".ll")
    tag = hashlib.sha256(ll.read_bytes()).hexdigest()[:12]
    cache = WORK / f"{name}_{tag}.json"
    if cache.exists():
        d1, dram = json.loads(cache.read_text())
    else:
        target = [f"--target={platform.machine().replace('arm64', 'aarch64')}-linux-gnu"]
        subprocess.run([CLANG, *target, "-O3", "-fPIC", "-c", str(ll), "-o", str(WORK / f"{name}.o")], check=True, capture_output=True)
        linux(f"gcc -O2 -DKERNEL=_mlir_ciface_{name} traffic_driver.c {name}.o -lm -o {name}")
        d1_all, ll_all = ll_misses(name, 1, [n] * 4)
        d1_rest, ll_rest = ll_misses(name, 0, [n] * 4)
        d1, dram = d1_all - d1_rest, ll_all - ll_rest
        cache.write_text(json.dumps([d1, dram]))
    record = {
        "n": n,
        "tiles": list(tiles),
        "order": list(order),
        "model_dram_bytes": predicted_dram(source, MACHINE_FILE),
        "simulated_dram_bytes": dram * LL["line_bytes"],
        "simulated_l1_misses": d1,
    }
    print(json.dumps(record), flush=True)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=sorted(TILES))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "dram_traffic.json")
    options = parser.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / "bench" / "traffic_driver.c", WORK)
    if not shutil.which("valgrind"):
        with open(REPO_ROOT / "bench" / "Dockerfile.cachegrind", "rb") as handle:
            subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-"], stdin=handle, check=True, stdout=subprocess.DEVNULL)

    cells = [(n, t, o) for n in options.sizes for t in TILES[n] for o in ORDERS if len(set(t)) > 1 or t[0] < n or o == ORDERS[0]]
    with ThreadPoolExecutor(options.jobs) as pool:
        records = list(pool.map(lambda cell: simulate(*cell), cells))

    summary = {}
    for n in options.sizes:
        rows = [r for r in records if r["n"] == n]
        model = [r["model_dram_bytes"] for r in rows]
        real = [r["simulated_dram_bytes"] for r in rows]
        pick = min(rows, key=lambda r: r["model_dram_bytes"])
        summary[str(n)] = {
            "schedules": len(rows),
            # Without real differences between the schedules there is nothing to rank.
            "spearman_model_vs_simulated": round(spearman(model, real), 3) if max(real) > 1.01 * min(real) else None,
            "median_ratio_model_to_simulated": round(sorted(m / s for m, s in zip(model, real))[len(rows) // 2], 2),
            "model_pick_traffic_over_best": round(pick["simulated_dram_bytes"] / min(real), 2),
        }
    options.out.write_text(
        json.dumps(
            {
                "source": "Cachegrind cache simulation, not hardware counters",
                "l1": L1,
                "last_level": LL,
                "summary": summary,
                "schedules": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
