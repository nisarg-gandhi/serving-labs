"""Summarize benchmark runs written by scripts/bench.sh.

Reads <config>_u<users>_r<repeat>_stats.csv files and prints, per config and
user count, the median across repeats plus each repeat's throughput.

Usage: uv run python scripts/summarize.py [results/raw/bench]
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

NAME = re.compile(r"(?P<config>[A-Za-z0-9_-]+?)_u(?P<users>\d+)_r(?P<rep>\d+)_stats\.csv$")


def read_aggregated(path: Path) -> dict[str, float]:
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["Name"] == "Aggregated":
                return {
                    "req_s": float(row["Requests/s"]),
                    "p50": float(row["50%"]),
                    "p99": float(row["99%"]),
                    "fails": float(row["Failure Count"]),
                }
    raise ValueError(f"no Aggregated row in {path}")


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/raw/bench")
    runs: dict[tuple[int, str], list[dict[str, float]]] = defaultdict(list)
    for path in sorted(folder.glob("*_stats.csv")):
        match = NAME.search(path.name)
        if match:
            key = (int(match["users"]), match["config"])
            runs[key].append(read_aggregated(path))

    if not runs:
        print(f"no benchmark CSVs found in {folder}")
        return

    width = max(len("config"), *(len(name) for _, name in runs))
    print(f"{'users':>5} {'config':>{width}} {'req/s':>8} {'p50 ms':>8} {'p99 ms':>8} {'fails':>6}  req/s per repeat")
    for (users, name), results in sorted(runs.items()):
        per_repeat = ", ".join(f"{r['req_s']:.1f}" for r in results)
        print(
            f"{users:>5} {name:>{width}} "
            f"{median(r['req_s'] for r in results):>8.1f} "
            f"{median(r['p50'] for r in results):>8.0f} "
            f"{median(r['p99'] for r in results):>8.0f} "
            f"{sum(r['fails'] for r in results):>6.0f}  {per_repeat}"
        )


if __name__ == "__main__":
    main()
