from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image

from axisym_heat_fem.config import MeshConfig, TimeConfig, load_config
from axisym_heat_fem.diagnostics import energy_balance
from axisym_heat_fem.solver import solve_transient
from axisym_heat_fem.velocity import CirculationVelocity
from axisym_heat_fem.visualization import (
    export_visualizations,
    plot_energy_balance,
    plot_matrix_structure,
    plot_mesh,
    plot_peclet,
    plot_residuals,
    plot_temperature,
    plot_temperature_history,
    plot_temperature_snapshots,
    plot_velocity,
    save_figure,
    save_temperature_animation,
    temperature_limits,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


@pytest.fixture(scope="module")
def case():
    c = load_config(CONFIG_PATH)
    c = replace(
        c,
        mesh=MeshConfig(3, 4),
        time=TimeConfig(0, 4, 1),
        output=replace(c.output, save_interval=1),
    )
    return c, solve_transient(c)


@pytest.mark.parametrize(
    "kind",
    [
        "mesh",
        "velocity",
        "peclet",
        "temperature",
        "snapshots",
        "history",
        "energy",
        "residuals",
        "matrix",
    ],
)
def test_render(case, kind, tmp_path):
    c, r = case
    mesh = r.system.mesh
    builders = {
        "mesh": lambda: plot_mesh(mesh),
        "velocity": lambda: plot_velocity(mesh, CirculationVelocity.from_config(c)),
        "peclet": lambda: plot_peclet(r.system),
        "temperature": lambda: plot_temperature(mesh, r.final_temperature, time=r.times[-1]),
        "snapshots": lambda: plot_temperature_snapshots(r),
        "history": lambda: plot_temperature_history(r, lower=20),
        "energy": lambda: plot_energy_balance(energy_balance(r)),
        "residuals": lambda: plot_residuals(r),
        "matrix": lambda: plot_matrix_structure(r.system.system_matrix),
    }
    fig = builders[kind]()
    assert isinstance(fig, Figure)
    assert fig.axes
    path = save_figure(fig, tmp_path / f"{kind}.png", dpi=60)
    with Image.open(path) as image:
        image.verify()
        assert image.width > 0 and image.height > 0


def test_constant_temperature(case, tmp_path):
    _, r = case
    mesh = r.system.mesh
    fig = plot_temperature(mesh, np.full(mesh.node_count, 20.0))
    assert fig.axes[0].collections[0].get_clim() == pytest.approx((19.99, 20.01))
    path = save_figure(fig, tmp_path / "constant.svg")
    assert "<svg" in path.read_text(encoding="utf-8")


def test_shared_scale_and_all_steps(case):
    _, r = case
    # An extremum in an unsaved layer must still determine the color range.
    reduced = replace(
        r,
        times=r.times[[0, -1]],
        temperatures=r.temperatures[[0, -1]],
        statistics=(replace(r.statistics[0], minimum_temperature=10.0), *r.statistics[1:]),
    )
    bounds = temperature_limits(reduced)
    assert bounds[0] == 10.0
    fig = plot_temperature_snapshots(reduced)
    for ax in fig.axes[:2]:
        assert ax.collections[0].get_clim() == pytest.approx(bounds)
        assert ax.get_aspect() == 1.0


def test_zero_velocity_and_peclet(case):
    c, _ = case
    c = replace(c, max_speed=0)
    r = solve_transient(c)
    for fig in (
        plot_velocity(r.system.mesh, CirculationVelocity.from_config(c)),
        plot_peclet(r.system),
    ):
        fig.canvas.draw()
    assert r.system.peclet.max() == 0


def test_animation(case, tmp_path):
    _, r = case
    path = save_temperature_animation(r, tmp_path / "animation.gif", dpi=60, max_frames=3)
    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames == 3
        assert image.info["duration"] > 0
        for i in range(image.n_frames):
            image.seek(i)
            image.load()


def test_export(case, tmp_path):
    c, r = case
    paths = export_visualizations(
        r,
        CirculationVelocity.from_config(c),
        tmp_path / "plots",
        balance=energy_balance(r),
        animation=False,
        dpi=50,
    )
    assert len(paths) == 9
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)
    assert {p.stem for p in paths} == {
        "mesh",
        "velocity",
        "peclet",
        "temperature_final",
        "temperature_snapshots",
        "temperature_history",
        "residuals",
        "matrix_structure",
        "energy_balance",
    }


@pytest.mark.parametrize("values", [1.0, [1, 2], [np.nan], [1 + 2j]])
def test_invalid_temperature(case, values):
    _, r = case
    with pytest.raises(ValueError):
        plot_temperature(r.system.mesh, values)


@pytest.mark.parametrize("limits", [(20, 20), (30, 40), (0, np.inf)])
def test_invalid_limits(case, limits):
    _, r = case
    with pytest.raises(ValueError):
        plot_temperature(r.system.mesh, r.temperatures[0], limits=limits)


def test_invalid_options(case, tmp_path):
    c, r = case
    with pytest.raises(ValueError):
        plot_velocity(r.system.mesh, CirculationVelocity.from_config(c), samples=1)
    with pytest.raises(ValueError):
        plot_temperature_snapshots(r, max_frames=1)
    with pytest.raises(ValueError):
        plot_temperature_history(r, lower=np.nan)
    with pytest.raises(ValueError):
        plot_matrix_structure(np.eye(2))
    with pytest.raises(ValueError):
        save_figure(Figure(), tmp_path / "bad.pdf")
    with pytest.raises(ValueError):
        save_temperature_animation(r, tmp_path / "bad.png")
    with pytest.raises(ValueError):
        save_temperature_animation(r, tmp_path / "bad.gif", fps=0)
