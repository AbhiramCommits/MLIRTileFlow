#!/usr/bin/env python3
"""Check the locality cost model's report for the schedules in cost-model.mlir."""

import json
import subprocess
import sys

MIB = 1 << 20


def main() -> int:
    tool, machine, source = sys.argv[1:4]
    output = subprocess.check_output(
        [tool, f"-tileflow-locality-report=machine={machine}", source], text=True
    )
    report = json.loads(output.splitlines()[0])
    ops = {tuple(op["tiles"]): op for op in report["ops"]}

    # 512 x 512 x 512 touches 3 MiB, which fits the 4 MiB cache: whatever the
    # tiles, every byte is fetched once.
    for tiles in ((512, 512, 512), (32, 32, 32)):
        assert ops[tiles]["dram_bytes"] == 3 * MIB, ops[tiles]
    # In the first cache, 64 rows of 2 KiB compete for the room of 32.
    assert ops[(32, 32, 32)]["bytes_per_level"][0] < ops[(512, 512, 512)]["bytes_per_level"][0] / 10

    # 1024 x 1024 x 1024 does not fit: untiled, B is read again for every row of A.
    untiled, tiled = ops[(1024, 1024, 1024)], ops[(64, 64, 64)]
    assert untiled["dram_bytes"] >= 1024 * 4 * MIB, untiled
    assert tiled["dram_bytes"] < untiled["dram_bytes"] / 10, tiled
    assert tiled["arithmetic_intensity"] > untiled["arithmetic_intensity"]
    assert len(tiled["bytes_per_level"]) == len(report["levels"])
    assert tiled["reuse_distance_histogram"], "missing reuse histogram"

    over = ops[(256, 256, 256)]
    assert not over["feasible"], "over-capacity schedule must be rejected"
    assert "scratchpad" in over.get("reason", ""), over
    return 0


if __name__ == "__main__":
    sys.exit(main())
