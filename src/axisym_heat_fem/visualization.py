"""Headless plots of actual P1 FEM fields and numerical diagnostics."""

import math
from pathlib import Path

import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation, TriContourSet
from numpy.typing import ArrayLike
from scipy.sparse import issparse

from axisym_heat_fem.assembly import GlobalSystem
from axisym_heat_fem.diagnostics import EnergyBalance
from axisym_heat_fem.elements import VelocityField
from axisym_heat_fem.mesh import Mesh
from axisym_heat_fem.solver import TransientResult


def _figure(width: float = 6.4, height: float = 5.0) -> Figure:
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _tri(mesh: Mesh) -> Triangulation:
    return Triangulation(*mesh.nodes.T, triangles=mesh.elements)


def _section(ax: Axes, mesh: Mesh) -> None:
    ax.set(xlabel="r (m)", ylabel="z (m)", xlim=(0, mesh.radius), ylim=(0, mesh.height))
    ax.set_aspect("equal", adjustable="box")


def _values(values: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError("Plot data must be real")
    data = np.asarray(raw, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite plot data of shape {shape}")
    return data


def _limits(data: np.ndarray, limits: tuple[float, float] | None) -> tuple[float, float]:
    low, high = float(data.min()), float(data.max())
    if limits is not None:
        a, b = limits
        if not (math.isfinite(a) and math.isfinite(b) and a < b and a <= low and b >= high):
            raise ValueError("Color limits must be finite, increasing and include all data")
        return a, b
    if low == high:
        pad = max(0.01, abs(low) * 1e-6)
        return low - pad, high + pad
    return low, high


def plot_mesh(mesh: Mesh) -> Figure:
    """Triangular mesh with the four boundary types."""
    fig = _figure()
    ax = fig.subplots()
    ax.triplot(_tri(mesh), color="0.65", linewidth=0.45)
    for edges, label, color in (
        (mesh.bottom_edges, "Neumann: bottom", "tab:red"),
        (mesh.axis_edges, "Symmetry: axis", "0.25"),
        (mesh.wall_edges, "Robin: wall", "tab:blue"),
        (mesh.top_edges, "Robin: top", "tab:green"),
    ):
        ax.add_collection(
            LineCollection(mesh.nodes[edges], colors=color, linewidths=2, label=label)
        )
    _section(ax, mesh)
    ax.set_title(f"P1 mesh: {mesh.node_count} nodes, {mesh.element_count} triangles")
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1), fontsize=8)
    return fig


def plot_velocity(mesh: Mesh, velocity: VelocityField, *, samples: int = 21) -> Figure:
    """Velocity vectors on a regular sampling grid, colored by physical speed."""
    if type(samples) is not int or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    r, z = np.meshgrid(np.linspace(0, mesh.radius, samples), np.linspace(0, mesh.height, samples))
    points = np.column_stack((r.ravel(), z.ravel()))
    v = _values(velocity(points), points.shape)
    speed = np.linalg.norm(v, axis=1)
    fig = _figure()
    ax = fig.subplots()
    maximum = float(speed.max())
    # The longest arrow is 80% of the smaller sampling step.
    arrow_length = 0.8 * min(mesh.radius, mesh.height) / (samples - 1)
    scale = maximum / arrow_length if maximum > 0 else 1.0
    arrows = ax.quiver(
        *points.T,
        *v.T,
        speed,
        angles="xy",
        scale_units="xy",
        scale=scale,
        cmap="viridis",
        norm=Normalize(0, maximum if maximum > 0 else 1),
    )
    fig.colorbar(arrows, ax=ax, label="Speed (m/s)")
    if maximum == 0:
        ax.text(0.5, 0.5, "Zero velocity", transform=ax.transAxes, ha="center")
    _section(ax, mesh)
    ax.set_title("Prescribed velocity field")
    return fig


def plot_peclet(system: GlobalSystem) -> Figure:
    """Elementwise (not nodal) Peclet numbers; log1p scale supports zero flow."""
    mesh = system.mesh
    pe = _values(system.peclet, (mesh.element_count,))
    if np.any(pe < 0):
        raise ValueError("Peclet numbers must be nonnegative")
    fig = _figure()
    ax = fig.subplots()
    logged = np.log10(1 + pe)
    image = ax.tripcolor(
        _tri(mesh),
        facecolors=logged,
        shading="flat",
        cmap="viridis",
        vmin=0,
        vmax=max(float(logged.max()), 1e-12),
    )
    fig.colorbar(image, ax=ax, label="log10(1 + Pe)")
    _section(ax, mesh)
    ax.set_title(f"Element Peclet numbers (max {pe.max():.3g})")
    return fig


def _temperature(
    ax: Axes, mesh: Mesh, data: np.ndarray, limits: tuple[float, float], time: float, isolines: bool
) -> TriContourSet:
    if not math.isfinite(time):
        raise ValueError("Time must be finite")
    levels = np.linspace(*limits, 41)
    tri = _tri(mesh)
    image = ax.tricontourf(tri, data, levels=levels, cmap="inferno")
    if isolines and data.min() < data.max():
        lines = levels[5:-1:5]
        lines = lines[(lines > data.min()) & (lines < data.max())]
        if lines.size:
            ax.tricontour(tri, data, levels=lines, colors="white", linewidths=0.65)
    _section(ax, mesh)
    ax.set_title(f"t = {time:g} s | min {data.min():.2f}, max {data.max():.2f} °C")
    return image


def plot_temperature(
    mesh: Mesh,
    temperatures: ArrayLike,
    *,
    time: float = 0,
    limits: tuple[float, float] | None = None,
    isolines: bool = True,
) -> Figure:
    """Filled contours of the continuous, piecewise-linear temperature field."""
    data = _values(temperatures, (mesh.node_count,))
    bounds = _limits(data, limits)
    fig = _figure()
    ax = fig.subplots()
    image = _temperature(ax, mesh, data, bounds, time, isolines)
    fig.colorbar(image, ax=ax, ticks=np.linspace(*bounds, 9), label="Temperature (°C)")
    return fig


def temperature_limits(result: TransientResult) -> tuple[float, float]:
    """Include extrema from every time step, even unsaved temperature fields."""
    data = result.temperatures
    low = min(float(data.min()), *(s.minimum_temperature for s in result.statistics))
    high = max(float(data.max()), *(s.maximum_temperature for s in result.statistics))
    return _limits(np.array([low, high]), None)


def plot_temperature_snapshots(result: TransientResult, *, max_frames: int = 6) -> Figure:
    if type(max_frames) is not int or max_frames < 2:
        raise ValueError("max_frames must be an integer >= 2")
    ids = np.linspace(0, len(result.times) - 1, min(max_frames, len(result.times)), dtype=int)
    cols = min(3, len(ids))
    rows = math.ceil(len(ids) / cols)
    fig = _figure(3.9 * cols, 4.2 * rows)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    bounds = temperature_limits(result)
    for ax, i in zip(axes, ids, strict=False):
        image = _temperature(
            ax, result.system.mesh, result.temperatures[i], bounds, float(result.times[i]), False
        )
        ax.title.set_fontsize(9)
    for ax in axes[len(ids) :]:
        ax.set_visible(False)
    fig.colorbar(image, ax=list(axes[: len(ids)]), label="Temperature (°C)")
    return fig


def plot_temperature_history(result: TransientResult, *, lower: float | None = None) -> Figure:
    fig = _figure(7.5, 5)
    ax = fig.subplots()
    u = result.temperatures[0]
    weights = np.asarray(result.system.mass.sum(axis=0)).ravel()
    times = [result.times[0], *(s.time for s in result.statistics)]
    for name, initial, attr in (
        ("Minimum", u.min(), "minimum_temperature"),
        ("Volume mean", weights @ u / weights.sum(), "mean_temperature"),
        ("Maximum", u.max(), "maximum_temperature"),
    ):
        ax.plot(times, [initial, *(getattr(s, attr) for s in result.statistics)], label=name)
    if lower is not None:
        if not math.isfinite(lower):
            raise ValueError("Lower bound must be finite")
        ax.axhline(lower, color="0.3", linestyle="--", label="Physical lower bound")
    ax.set(xlabel="Time (s)", ylabel="Temperature (°C)", title="Temperature history")
    ax.grid(alpha=0.25)
    ax.legend()
    return fig


def plot_energy_balance(balance: EnergyBalance) -> Figure:
    fig = _figure(7.5, 6.5)
    ax, residual = fig.subplots(2, 1, sharex=True)
    for data, label in (
        (balance.neumann_energy, "Neumann input"),
        (balance.volume_energy, "Volume input"),
        (balance.stored_energy, "Stored energy change"),
        (balance.robin_loss, "Robin heat loss"),
    ):
        ax.plot(balance.times, data, label=label)
    ax.set(ylabel="Energy (J)", title="Discrete energy balance")
    ax.legend()
    residual.plot(balance.times, balance.residual)
    residual.set(xlabel="Time (s)", ylabel="Balance residual (J)")
    for axis in (ax, residual):
        axis.grid(alpha=0.25)
    return fig


def plot_residuals(result: TransientResult) -> Figure:
    fig = _figure(7.5, 6.5)
    ax, iterations = fig.subplots(2, 1, sharex=True)
    times = [s.time for s in result.statistics]
    values = np.array([s.relative_residual for s in result.statistics])
    # Zero residuals are displayed at a labeled numerical plotting floor only.
    floor = min(1e-18, float(values[values > 0].min()) / 10) if np.any(values > 0) else 1e-18
    floor = max(floor, np.nextafter(0.0, 1.0))
    ax.semilogy(times, np.maximum(values, floor))
    ax.set(ylabel="Relative residual", title=f"Linear solver: {result.method}")
    if np.any(values == 0):
        ax.text(0.02, 0.03, f"Zero residuals shown at {floor:.1e}", transform=ax.transAxes)
    iterations.plot(times, [s.iterations for s in result.statistics])
    iterations.set(xlabel="Time (s)", ylabel="Callback count")
    for axis in (ax, iterations):
        axis.grid(alpha=0.25)
    return fig


def plot_matrix_structure(matrix: object) -> Figure:
    if not issparse(matrix):
        raise ValueError("Expected a sparse matrix")
    fig = _figure()
    ax = fig.subplots()
    ax.spy(matrix, markersize=1)
    ax.set(
        xlabel="Column",
        ylabel="Row",
        title=f"Sparse matrix: {matrix.shape[0]} × {matrix.shape[1]}",
    )
    return fig


def save_figure(fig: Figure, path: str | Path, *, dpi: int = 160) -> Path:
    path = Path(path)
    if path.suffix.lower() not in {".png", ".svg"}:
        raise ValueError("Figure output must be PNG or SVG")
    if type(dpi) is not int or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path


def save_temperature_animation(
    result: TransientResult, path: str | Path, *, fps: int = 3, dpi: int = 100, max_frames: int = 60
) -> Path:
    """Write a GIF of saved layers, with a fixed color scale and bounded frame count."""
    path = Path(path)
    if path.suffix.lower() != ".gif":
        raise ValueError("Animation output must be GIF")
    if any(type(x) is not int or x < 1 for x in (fps, dpi)):
        raise ValueError("fps and dpi must be positive integers")
    if type(max_frames) is not int or max_frames < 2:
        raise ValueError("max_frames must be an integer >= 2")
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.linspace(0, len(result.times) - 1, min(max_frames, len(result.times)), dtype=int)
    bounds = temperature_limits(result)
    fig = _figure()
    fig.set_layout_engine(None)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(path), dpi):
        for i in ids:
            fig.clear()
            ax = fig.add_axes((0.14, 0.13, 0.64, 0.76))
            image = _temperature(
                ax,
                result.system.mesh,
                result.temperatures[i],
                bounds,
                float(result.times[i]),
                False,
            )
            cax = fig.add_axes((0.82, 0.13, 0.035, 0.76))
            fig.colorbar(image, cax=cax, label="Temperature (°C)")
            writer.grab_frame()
    return path


def export_visualizations(
    result: TransientResult,
    velocity: VelocityField,
    directory: str | Path,
    *,
    balance: EnergyBalance | None = None,
    animation: bool = True,
    lower: float | None = None,
    dpi: int = 160,
) -> tuple[Path, ...]:
    """Save the standard figure set. Pass the actual velocity used for the solve."""
    root = Path(directory)
    mesh = result.system.mesh
    figures = (
        ("mesh", plot_mesh(mesh)),
        ("velocity", plot_velocity(mesh, velocity)),
        ("peclet", plot_peclet(result.system)),
        (
            "temperature_final",
            plot_temperature(
                mesh,
                result.final_temperature,
                time=float(result.times[-1]),
                limits=temperature_limits(result),
            ),
        ),
        ("temperature_snapshots", plot_temperature_snapshots(result)),
        ("temperature_history", plot_temperature_history(result, lower=lower)),
        ("residuals", plot_residuals(result)),
        ("matrix_structure", plot_matrix_structure(result.system.system_matrix)),
    )
    paths = [save_figure(fig, root / f"{name}.png", dpi=dpi) for name, fig in figures]
    if balance is not None:
        paths.append(
            save_figure(plot_energy_balance(balance), root / "energy_balance.png", dpi=dpi)
        )
    if animation:
        paths.append(save_temperature_animation(result, root / "temperature.gif"))
    return tuple(paths)
