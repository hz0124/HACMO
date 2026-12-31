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
    assert table["published_full"][:2] == ["11.08%", "-"]
    assert table["alg2_online"] == ["17.60%", "18.11%", "9.078", "2.066"]
    assert table["lane_exit"][0] == "18.72%"
    assert table["rail_budget"][0] == "-0.61%"
    assert "mean MoE latency reduction: -1.46%" in output


def test_matched_input_sweep():
    output = subprocess.check_output([sys.executable, ONLINE / "summarize.py", "--matched"], text=True)
    rows = [line.split() for line in output.splitlines()[-5:]]
    assert rows == [
        ["A", "16.95%", "22.47%", "8/8"],
        ["L", "22.42%", "29.42%", "8/8"],
        ["P", "19.93%", "27.04%", "8/8"],
        ["R", "17.98%", "22.03%", "8/8"],
        ["T", "14.71%", "18.11%", "8/8"],
    ]


def test_plan_groups_steps_without_leaking_across_windows(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(ONLINE))
    from traffic import _plan

    dispatch = np.zeros((16, 256, 256), dtype=np.int64)
    for rank in range(256):
        dispatch[:, rank, (rank + 64) % 256] = 7168
    dispatch[:8, 1, 65] *= 4
    _plan(tmp_path / "steps", dispatch, 8, 4)
    _plan(tmp_path / "tail", dispatch.reshape(2, 8, 256, 256).sum(axis=1), 1, 4)
    steps = (tmp_path / "steps").read_text().splitlines()
    tail = (tmp_path / "tail").read_text().splitlines()
    assert steps[0] == "8 2" and tail[0] == "1 2"
    assert steps[1:] == tail[1:] and len(steps) == 1 + 2 * 64
    assert all(sum(map(float, row.split())) == pytest.approx(4) for row in steps[1:])
    assert float(steps[1].split()[1]) > float(steps[65].split()[1])


@pytest.mark.parametrize("policy", ["plan_lane", "alg2_online", "lane_exit", "rail_budget", "off"])
def test_only_offline_control_gets_the_plan(tmp_path, monkeypatch, policy):
    monkeypatch.syspath_prepend(str(ONLINE))
    import replay

    monkeypatch.setenv("ALG_PLAN", "unexpected-inherited-file")
    topology, batch = replay.GRID[0]
    folder = tmp_path / "inputs" / f"{topology}_{batch}" / "L"

    def inspect(command, *, env, **kwargs):
        assert env["ALG_POLICY"] == policy and env["ALG_FIRST_STEP"] == "0"
        assert env.get("ALG_PLAN") == (str(folder / "plan.txt") if policy == "plan_lane" else None)
        assert f"--workload-configuration={folder}/supernode_moe" in command
        raise StopIteration

    monkeypatch.setattr(replay.subprocess, "run", inspect)
    with pytest.raises(StopIteration):
        replay.run(tmp_path, tmp_path, topology, batch, policy, case="L")


@pytest.mark.parametrize("case,field", [("P", "off_ns"), ("T", "alg2_online_ns"), ("T", "trace_sha256")])
def test_reject_unmatched_controls(tmp_path, case, field):
    with (ONLINE / "matched.csv").open() as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if r["input"] == case and r["batch_size"] == "64")
    row[field] += "0"
    path = tmp_path / "matched.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = subprocess.run([sys.executable, ONLINE / "summarize.py", "--matched", path],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "mismatch" in result.stderr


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
