"""Compare prescribed circulation and heat loss in the physical water model."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from axisym_heat_fem.config import ProblemConfig, load_config
from axisym_heat_fem.diagnostics import energy_balance, peclet_statistics, temperature_bounds
from axisym_heat_fem.mesh import Mesh
from axisym_heat_fem.solver import solve_transient


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    speed: float
    insulated: bool = False


SCENARIOS = (
    Scenario("still", 0.0),
    Scenario("weak", 0.001),
    Scenario("baseline", 0.01),
    Scenario("strong", 0.1),
    Scenario("stress", 1.0),
    Scenario("insulated", 0.01, True),
)


def scenario_config(base: ProblemConfig, scenario: Scenario) -> ProblemConfig:
    boundary = base.boundary
    if scenario.insulated:
        boundary = replace(
            boundary,
            wall=replace(boundary.wall, heat_transfer_coefficient=0.0),
            top=replace(boundary.top, heat_transfer_coefficient=0.0),
        )
    return replace(
        base,
        boundary=boundary,
        max_speed=scenario.speed,
        stabilization="supg" if scenario.speed else "none",
        linear_solver=replace(base.linear_solver, method="direct"),
        output=replace(base.output, save_interval=base.time.step),
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    fig.clear()


def _plots(output: Path, mesh: Mesh, fields: list[np.ndarray], histories: list[list[dict]]) -> None:
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.elements)
    lower = min(row["min_C"] for rows in histories for row in rows)
    upper = max(row["max_C"] for rows in histories for row in rows)
    if lower == upper:
        lower, upper = lower - 0.5, upper + 0.5
    fig = Figure(figsize=(10, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    levels = np.linspace(lower, upper, 41)
    for ax, scenario, field in zip(axes.flat, SCENARIOS, fields, strict=True):
        image = ax.tricontourf(tri, field, levels=levels, cmap="inferno", vmin=lower, vmax=upper)
        ax.set(title=f"{scenario.name}: {scenario.speed:g} m/s", xlabel="r (m)", ylabel="z (m)")
        ax.set_aspect("equal")
    fig.colorbar(image, ax=axes, label="Temperature (°C)", shrink=0.85)
    fig.suptitle(f"Final temperature at t = {histories[0][-1]['time_s']:g} s")
    _save(fig, output / "final_fields.png")

    for key, label, name in (
        ("mean_C", "Volume-weighted mean temperature (°C)", "mean_history"),
        ("std_C", "Volume-weighted temperature standard deviation (°C)", "uniformity_history"),
        ("min_C", "Minimum nodal temperature (°C)", "minimum_history"),
        ("max_C", "Maximum nodal temperature (°C)", "maximum_history"),
        ("robin_loss_J", "Cumulative Robin heat loss (J)", "heat_loss_history"),
    ):
        fig = Figure(figsize=(8, 5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for scenario, rows in zip(SCENARIOS, histories, strict=True):
            ax.plot(
                [row["time_s"] for row in rows], [row[key] for row in rows], label=scenario.name
            )
        if key == "min_C":
            ax.axhline(histories[0][0]["min_C"], color="black", linestyle="--", label="Initial T")
        ax.set(xlabel="Time (s)", ylabel=label)
        ax.grid(alpha=0.25)
        ax.legend()
        _save(fig, output / f"{name}.png")


def run_physical(base: ProblemConfig, output: Path, *, plots: bool = True) -> list[dict]:
    """Export all six scenarios without changing the source configuration.

    The lower temperature bound assumes the configured physical heating problem:
    no negative source, nonnegative heater power and ambient >= initial temperature.
    """
    if (
        base.source_value < 0
        or base.boundary.heating_power < 0
        or min(base.boundary.wall.ambient_temperature, base.boundary.top.ambient_temperature)
        < base.initial_temperature
    ):
        raise ValueError("Physical comparison requires heating and ambient >= initial temperature")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summaries, histories, fields = [], [], []
    for scenario in SCENARIOS:
        config = scenario_config(base, scenario)
        result = solve_transient(config)
        system = result.system
        mesh = system.mesh
        balance = energy_balance(result)
        bounds = temperature_bounds(result, lower=config.initial_temperature)
        pe = peclet_statistics(system.peclet)
        u = result.temperatures
        weights = np.asarray(system.mass.sum(axis=0)).ravel()
        mean = u @ weights / weights.sum()
        centered = u - mean[:, None]
        variance = np.einsum("ij,ij->i", centered, (system.mass @ centered.T).T) / weights.sum()
        std = np.sqrt(np.maximum(variance, 0.0))
        minimum, maximum = u.min(axis=1), u.max(axis=1)
        energy_residual = balance.residual
        rows = [
            {
                "scenario": scenario.name,
                "time_s": float(t),
                "min_C": float(minimum[i]),
                "mean_C": float(mean[i]),
                "max_C": float(maximum[i]),
                "std_C": float(std[i]),
                "stored_energy_J": float(balance.stored_energy[i]),
                "neumann_energy_J": float(balance.neumann_energy[i]),
                "volume_energy_J": float(balance.volume_energy[i]),
                "robin_loss_J": float(balance.robin_loss[i]),
                "energy_residual_J": float(energy_residual[i]),
            }
            for i, t in enumerate(result.times)
        ]
        idx = int(np.argmin(minimum))
        summaries.append(
            {
                "scenario": scenario.name,
                "speed_m_s": scenario.speed,
                "insulated": scenario.insulated,
                "stabilization": config.stabilization,
                "wall_alpha": config.boundary.wall.heat_transfer_coefficient,
                "top_alpha": config.boundary.top.heat_transfer_coefficient,
                "nodes": mesh.node_count,
                "elements": mesh.element_count,
                "steps": result.step_count,
                "dt_s": system.time_step,
                "final_time_s": float(result.times[-1]),
                "final_min_C": float(minimum[-1]),
                "final_mean_C": float(mean[-1]),
                "final_max_C": float(maximum[-1]),
                "final_std_C": float(std[-1]),
                "global_min_C": bounds.minimum,
                "global_max_C": bounds.maximum,
                "undershoot_C": bounds.undershoot,
                "global_min_time_s": float(result.times[idx]),
                "peclet_max": pe.maximum,
                "peclet_mean": pe.mean,
                "peclet_fraction_above_one": pe.fraction_above_one,
                "stored_energy_J": float(balance.stored_energy[-1]),
                "neumann_energy_J": float(balance.neumann_energy[-1]),
                "volume_energy_J": float(balance.volume_energy[-1]),
                "robin_loss_J": float(balance.robin_loss[-1]),
                "energy_residual_J": float(energy_residual[-1]),
                "max_power_residual_W": balance.max_power_residual,
                "max_relative_residual": max(s.relative_residual for s in result.statistics),
                "solve_seconds": result.elapsed_seconds,
            }
        )
        np.savez_compressed(
            output / f"{scenario.name}.npz",
            nodes=mesh.nodes,
            elements=mesh.elements,
            times=result.times,
            temperatures=u,
            peclet=system.peclet,
            tau=system.tau,
            mean=mean,
            standard_deviation=std,
        )
        histories.append(rows)
        fields.append(u[-1].copy())
    _write_csv(output / "comparison.csv", summaries)
    _write_csv(output / "history.csv", [row for rows in histories for row in rows])
    (output / "comparison.json").write_text(
        json.dumps(
            {"base_configuration": asdict(base), "scenarios": summaries},
            default=str,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    if plots:
        _plots(output, mesh, fields, histories)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/physical.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/physical_comparison"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    rows = run_physical(load_config(args.config), args.output, plots=not args.no_plots)
    for row in rows:
        print(
            f"{row['scenario']:10s} mean={row['final_mean_C']:.6f} "
            f"max={row['final_max_C']:.6f} std={row['final_std_C']:.6f} "
            f"undershoot={row['undershoot_C']:.6f} loss={row['robin_loss_J']:.6f} J"
        )
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
