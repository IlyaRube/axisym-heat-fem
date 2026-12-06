"""Verify the standalone analytical and convergence experiments end to end."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_module(module: str, output: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", module, "--output", str(output)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_analytical_exports(tmp_path):
    run_module("experiments.analytical", tmp_path)
    rows = json.loads((tmp_path / "analytical.json").read_text(encoding="utf-8"))
    cases = {row["case"]: row for row in rows}
    assert set(cases) == {
        "constant",
        "linear",
        "stationary",
        "temporal",
        "convection_none",
        "convection_supg",
    }
    for name in ("constant", "linear"):
        assert cases[name]["nodal_linf"] < 1e-10
    assert cases["temporal"]["volume_rmse"] == pytest.approx(0.25, abs=1e-10)
    for name in ("stationary", "convection_none", "convection_supg"):
        assert 0 < cases[name]["volume_rmse"] < 0.01
    for name, row in cases.items():
        assert row["max_relative_residual"] < 1e-10
        with np.load(tmp_path / f"{name}.npz", allow_pickle=False) as data:
            assert data["temperatures"].shape == (5, 117)
            assert data["times"][-1] == 1
            assert np.max(np.abs(data["temperatures"][-1] - data["exact_final"])) == pytest.approx(
                row["nodal_linf"], abs=1e-12
            )
    assert (tmp_path / "analytical.csv").is_file()


def test_convergence_exports(tmp_path):
    run_module("experiments.convergence", tmp_path)
    with (tmp_path / "spatial_convergence.csv").open(encoding="utf-8", newline="") as stream:
        spatial = list(csv.DictReader(stream))
    assert len(spatial) == 12
    for name in ("stationary", "convection_none", "convection_supg"):
        rows = [row for row in spatial if row["case"] == name]
        assert len(rows) == 4
        assert [int(row["nr"]) for row in rows] == [4, 8, 16, 32]
        assert all(float(row["dt"]) == 0.25 for row in rows)
        assert all(1.8 < float(row["order_l2"]) < 2.2 for row in rows[1:])
    with (tmp_path / "temporal_convergence.csv").open(encoding="utf-8", newline="") as stream:
        temporal = list(csv.DictReader(stream))
    assert len(temporal) == 5
    volume = math.pi * 1.5
    for row in temporal:
        assert float(row["l2"]) == pytest.approx(math.sqrt(volume) * float(row["dt"]), abs=1e-10)
    assert all(float(row["order_l2"]) == pytest.approx(1, abs=1e-9) for row in temporal[1:])
    for filename in ("spatial_convergence.png", "temporal_convergence.png"):
        assert (tmp_path / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
