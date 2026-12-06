import sys
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

import axisym_heat_fem


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_package_import() -> None:
    assert axisym_heat_fem.__name__ == "axisym_heat_fem"


def test_numpy_matrix_operations() -> None:
    matrix = np.array(
        [
            [2.0, 1.0],
            [1.0, 3.0],
        ]
    )

    vector = np.array([1.0, 2.0])

    result = matrix @ vector

    expected = np.array([4.0, 7.0])

    np.testing.assert_allclose(result, expected)


def test_scipy_sparse_solver() -> None:
    matrix = csr_matrix(
        [
            [4.0, -1.0, 0.0],
            [-1.0, 4.0, -1.0],
            [0.0, -1.0, 3.0],
        ]
    )

    expected = np.array([1.0, 2.0, 3.0])

    rhs = matrix @ expected

    solution = spsolve(matrix, rhs)

    np.testing.assert_allclose(
        solution,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

    residual = matrix @ solution - rhs

    assert np.linalg.norm(residual) < 1e-12


def test_matplotlib_plot(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 100)
    y = np.sin(np.pi * x)

    fig, ax = plt.subplots()

    ax.plot(x, y)
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.grid(True)

    output_path = tmp_path / "test_plot.png"

    try:
        fig.savefig(output_path, dpi=100)

        assert output_path.is_file()
        assert output_path.stat().st_size > 0
    finally:
        plt.close(fig)


def test_physical_config() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"

    with config_path.open("rb") as file:
        config = tomllib.load(file)

    assert config["geometry"]["radius"] > 0
    assert config["geometry"]["height"] > 0

    assert config["material"]["density"] > 0
    assert config["material"]["specific_heat"] > 0
    assert config["material"]["thermal_conductivity"] > 0

    assert config["mesh"]["radial_divisions"] > 0
    assert config["mesh"]["vertical_divisions"] > 0

    assert config["time"]["step"] > 0
    assert config["time"]["end"] > config["time"]["start"]

    assert config["velocity"]["max_speed"] >= 0
    assert config["stabilization"]["method"] in {
        "none",
        "supg",
    }
