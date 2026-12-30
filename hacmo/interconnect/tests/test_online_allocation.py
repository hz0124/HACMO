"""Fast checks using the compact replay table, without rebuilding ASTRA-Sim."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

ONLINE = Path(__file__).resolve().parents[1] / "experiments/online"


def test_online_summary():
    output = subprocess.check_output([sys.executable, ONLINE / "summarize.py"], text=True)
    table = {row.split()[0]: row.split()[1:] for row in output.splitlines()}
    assert table["published_full"][0] == "11.08%"
    assert table["alg2_online"] == ["17.60%", "18.11%", "9.078", "2.066"]
    assert table["lane_exit"][0] == "18.72%"
    assert table["rail_budget"][0] == "-0.61%"
    assert "mean MoE latency reduction: -1.46%" in output


@pytest.mark.parametrize("problem", ["duplicate", "clock", "result"])
def test_reject_invalid_replay(tmp_path, problem):
    with (ONLINE / "timings.csv").open() as f:
        rows = list(csv.DictReader(f))
    if problem == "duplicate":
        rows[0] = rows[1]
    else:
        column = "stock_idle_ns" if problem == "clock" else "alg2_online_ns"
        rows[0][column] = str(int(rows[0][column]) + 1)
    path = tmp_path / "timings.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = subprocess.run([sys.executable, ONLINE / "summarize.py", path],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "ValueError" in result.stderr
