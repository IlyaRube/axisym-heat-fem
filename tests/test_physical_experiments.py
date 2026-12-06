"""Physical comparison: conservation, exported fields and reproducibility."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from experiments.physical import SCENARIOS, run_physical, scenario_config

from axisym_heat_fem.config import load_config
from axisym_heat_fem.solver import solve_transient

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


def test_scenario_config():
    base = load_config(CONFIG)
    for scenario in SCENARIOS:
        config = scenario_config(base, scenario)
        assert config.max_speed == scenario.speed
        assert config.time == base.time
        assert config.mesh == base.mesh
        assert config.material == base.material
        assert config.output.save_interval == base.time.step
        assert config.stabilization == ("supg" if scenario.speed else "none")
        expected = 0 if scenario.insulated else base.boundary.wall.heat_transfer_coefficient
        assert config.boundary.wall.heat_transfer_coefficient == expected
    assert base.output.save_interval == 60
    assert base.boundary.wall.heat_transfer_coefficient == 10


def test_full_physical_comparison(tmp_path):
    base = load_config(CONFIG)
    rows = run_physical(base, tmp_path)
    assert len(rows) == 6
    by_name = {row["scenario"]: row for row in rows}
    for row in rows:
        assert row["steps"] == 600
        assert row["neumann_energy_J"] == pytest.approx(60000, abs=1e-8)
        assert abs(row["energy_residual_J"]) < 1e-5
        assert row["max_relative_residual"] < 1e-10
        with np.load(tmp_path / f"{row['scenario']}.npz", allow_pickle=False) as data:
            u = data["temperatures"]
            assert u.shape == (601, 651)
            assert data["times"][-1] == 600
            assert u.min() == pytest.approx(row["global_min_C"])
            assert u[-1].max() == pytest.approx(row["final_max_C"])
            assert data["standard_deviation"][-1] == pytest.approx(row["final_std_C"])
            assert data["standard_deviation"][0] < 1e-10
    insulated = by_name["insulated"]
    assert insulated["robin_loss_J"] == 0
    expected = base.initial_temperature + 60000 / (base.mass * base.material.specific_heat)
    assert insulated["final_mean_C"] == pytest.approx(expected, abs=1e-9)
    assert by_name["still"]["peclet_max"] == 0
    baseline = solve_transient(base)
    np.testing.assert_allclose(
        by_name["baseline"]["final_mean_C"],
        baseline.statistics[-1].mean_temperature,
        atol=1e-10,
        rtol=0,
    )
    u = baseline.final_temperature - baseline.statistics[-1].mean_temperature
    expected_std = np.sqrt(u @ baseline.system.mass @ u / baseline.system.mass.sum())
    assert by_name["baseline"]["final_std_C"] == pytest.approx(expected_std, abs=1e-10)
    with (tmp_path / "history.csv").open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    assert len(history) == 6 * 601
    exported = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert exported["scenarios"] == rows
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert len(list(tmp_path.iterdir())) == 15
    for path in tmp_path.glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_no_plots(tmp_path):
    base = load_config(CONFIG)
    base = replace(
        base,
        mesh=replace(base.mesh, radial_divisions=2, vertical_divisions=3),
        time=replace(base.time, end=2.0),
    )
    rows = run_physical(base, tmp_path, plots=False)
    assert len(rows) == 6
    assert all(row["steps"] == 2 for row in rows)
    assert not list(tmp_path.glob("*.png"))


def test_invalid_heating(tmp_path):
    base = replace(load_config(CONFIG), source_value=-1.0)
    with pytest.raises(ValueError, match="requires heating"):
        run_physical(base, tmp_path)
