import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from axisym_heat_fem.__main__ import main

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


def _args(root):
    return [
        "--config",
        str(CONFIG),
        "--output",
        str(root),
        "--radial-divisions",
        "3",
        "--vertical-divisions",
        "4",
        "--end-time",
        "4",
        "--condition",
        "none",
    ]


def _summary(root):
    return json.loads((root / "summary.json").read_text(encoding="utf-8"))


def test_data_exports(tmp_path, capsys):
    assert main([*_args(tmp_path), "--no-plots"]) == 0
    s = _summary(tmp_path)
    assert s["steps"] == 4 and s["saved_layers"] == 5
    assert s["nodes"] == 20 and s["elements"] == 24
    assert s["configuration"]["output"]["save_interval"] == 1
    assert s["requested_save_interval_s"] == 60
    assert s["energy_balance"]["neumann_energy_J"] == pytest.approx(400)
    assert abs(s["energy_balance"]["residual_J"]) < 1e-7
    assert set(s["files"]) == {p.name for p in tmp_path.iterdir()}
    with np.load(tmp_path / "solution.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["times"], np.arange(5))
        assert data["temperatures"].shape == (5, 20)
        assert data["elements"].shape == (24, 3)
        assert data["peclet"].shape == (24,)
        assert data["tau"].shape == (24,)
        assert data["temperatures"][-1].max() == s["final_statistics"]["maximum_temperature"]
    with (tmp_path / "step_statistics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4 and rows[-1]["step"] == "4"
    with (tmp_path / "energy_balance.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 5 and rows[0]["step_power_residual_W"] == ""
    assert "WARNING: temperature undershoot" in capsys.readouterr().out


def test_sparse_snapshots_and_overrides(tmp_path):
    assert (
        main(
            [
                *_args(tmp_path),
                "--no-plots",
                "--no-energy-balance",
                "--save-interval",
                "2",
                "--max-speed",
                "0",
                "--stabilization",
                "none",
                "--time-step",
                "0.5",
                "--method",
                "gmres",
                "--no-ilu",
            ]
        )
        == 0
    )
    s = _summary(tmp_path)
    assert s["steps"] == 8 and s["saved_layers"] == 3
    assert s["method"] == "gmres" and not s["uses_ilu"]
    assert s["energy_balance"] is None and s["condition_numbers"] is None
    assert s["peclet"]["maximum"] == 0
    assert s["configuration"]["max_speed"] == 0
    assert not (tmp_path / "energy_balance.csv").exists()
    with np.load(tmp_path / "solution.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["times"], [0, 2, 4])
        np.testing.assert_array_equal(data["tau"], 0)


@pytest.mark.parametrize("mode", ["estimate", "exact"])
def test_condition(tmp_path, mode):
    assert main([*_args(tmp_path), "--no-plots", "--condition", mode]) == 0
    cond = _summary(tmp_path)["condition_numbers"]
    assert cond["one_norm_estimate"] >= 1
    if mode == "exact":
        assert cond["two_norm"] >= 1
    else:
        assert cond["two_norm"] is None


@pytest.mark.parametrize("animation", [False, True])
def test_plots(tmp_path, animation):
    args = _args(tmp_path)
    if not animation:
        args.append("--no-animation")
    assert main(args) == 0
    s = _summary(tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 9
    assert len(s["files"]) == (14 if animation else 13)
    if animation:
        with Image.open(tmp_path / "temperature.gif") as image:
            assert image.n_frames == 5
    else:
        assert not (tmp_path / "temperature.gif").exists()


@pytest.mark.parametrize(
    "options",
    [
        ["--radial-divisions", "0"],
        ["--max-speed", "nan"],
        ["--max-speed", "-1"],
        ["--time-step", "0"],
        ["--time-step", "3"],
        ["--end-time", "0"],
        ["--save-interval", "0"],
        ["--radial-divisions", "1000", "--condition", "exact"],
    ],
)
def test_invalid_options(tmp_path, capsys, options):
    assert main([*_args(tmp_path), "--no-plots", *options]) == 1
    assert "Error:" in capsys.readouterr().err
    assert not (tmp_path / "summary.json").exists()


def test_missing_config(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.toml")]) == 1
    assert "Error:" in capsys.readouterr().err


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--no-energy-balance" in capsys.readouterr().out


def test_module_entrypoint(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-m", "axisym_heat_fem", *_args(tmp_path), "--no-plots"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Steps: 4; saved layers: 5" in completed.stdout
    assert (tmp_path / "summary.json").is_file()
