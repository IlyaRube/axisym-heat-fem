"""Command-line runner and reproducible exports for the physical FEM problem."""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from axisym_heat_fem.config import ProblemConfig, load_config
from axisym_heat_fem.diagnostics import (
    EnergyBalance,
    condition_numbers,
    energy_balance,
    matrix_statistics,
    peclet_statistics,
    temperature_bounds,
)
from axisym_heat_fem.solver import StepStatistics, TransientResult, solve_transient
from axisym_heat_fem.velocity import CirculationVelocity
from axisym_heat_fem.visualization import export_visualizations


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Axisymmetric heat transfer FEM solver")
    parser.add_argument("--config", type=Path, default=Path("configs/physical.toml"))
    parser.add_argument("--output", type=Path, help="Output directory (relative to current cwd)")
    parser.add_argument("--radial-divisions", type=int)
    parser.add_argument("--vertical-divisions", type=int)
    parser.add_argument("--max-speed", type=float, help="Maximum flow speed in m/s")
    parser.add_argument("--end-time", type=float, help="Final time in seconds")
    parser.add_argument("--time-step", type=float, help="Time step in seconds")
    parser.add_argument("--save-interval", type=float, help="Saved layer interval in seconds")
    parser.add_argument("--method", choices=("direct", "gmres", "bicgstab"))
    parser.add_argument("--stabilization", choices=("none", "supg"))
    parser.add_argument("--no-ilu", action="store_true", help="Disable iterative preconditioning")
    parser.add_argument("--no-plots", action="store_true", help="Only export numerical data")
    parser.add_argument("--no-animation", action="store_true", help="Skip the GIF")
    parser.add_argument(
        "--no-energy-balance",
        action="store_true",
        help="Skip energy diagnostics and retain only scheduled time layers",
    )
    parser.add_argument(
        "--condition",
        choices=("none", "estimate", "exact"),
        default="estimate",
        help="Condition diagnostics; exact adds dense SVD (up to 1000 nodes)",
    )
    return parser


def _choose(value, default):
    return default if value is None else value


def _configuration(args: argparse.Namespace) -> ProblemConfig:
    c = load_config(args.config)
    c = replace(
        c,
        mesh=replace(
            c.mesh,
            radial_divisions=_choose(args.radial_divisions, c.mesh.radial_divisions),
            vertical_divisions=_choose(args.vertical_divisions, c.mesh.vertical_divisions),
        ),
        time=replace(
            c.time,
            end=_choose(args.end_time, c.time.end),
            step=_choose(args.time_step, c.time.step),
        ),
        output=replace(
            c.output,
            directory=_choose(args.output, c.output.directory),
            save_interval=_choose(args.save_interval, c.output.save_interval),
        ),
        linear_solver=replace(c.linear_solver, method=_choose(args.method, c.linear_solver.method)),
        max_speed=_choose(args.max_speed, c.max_speed),
        stabilization=_choose(args.stabilization, c.stabilization),
    )
    if min(c.mesh.radial_divisions, c.mesh.vertical_divisions) < 1:
        raise ValueError("Mesh divisions must be positive integers")
    if not math.isfinite(c.max_speed) or c.max_speed < 0:
        raise ValueError("Maximum speed must be finite and nonnegative")
    if not all(math.isfinite(x) and x > 0 for x in (c.time.step, c.output.save_interval)):
        raise ValueError("Time step and save interval must be finite and positive")
    if not math.isfinite(c.time.end) or c.time.end <= c.time.start:
        raise ValueError("End time must be finite and greater than start time")
    ratio = (c.time.end - c.time.start) / c.time.step
    if (
        not math.isfinite(ratio)
        or ratio < 0.5
        or not math.isclose(ratio, round(ratio), abs_tol=1e-8, rel_tol=0)
    ):
        raise ValueError("Time interval must contain a positive integer number of steps")
    if c.linear_solver.method not in {"direct", "gmres", "bicgstab"}:
        raise ValueError("Unsupported solver; select direct, gmres or bicgstab")
    if args.condition == "exact" and c.mesh.node_count > 1000:
        raise ValueError("Exact condition number requires at most 1000 nodes")
    return c


def _write_data(result: TransientResult, root: Path, balance: EnergyBalance | None) -> list[Path]:
    mesh = result.system.mesh
    archive = root / "solution.npz"
    np.savez_compressed(
        archive,
        nodes=mesh.nodes,
        elements=mesh.elements,
        bottom_edges=mesh.bottom_edges,
        axis_edges=mesh.axis_edges,
        wall_edges=mesh.wall_edges,
        top_edges=mesh.top_edges,
        times=result.times,
        temperatures=result.temperatures,
        peclet=result.system.peclet,
        tau=result.system.tau,
    )
    statistics = root / "step_statistics.csv"
    with statistics.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(StepStatistics)])
        writer.writeheader()
        writer.writerows(asdict(s) for s in result.statistics)
    paths = [archive, statistics]
    if balance is not None:
        path = root / "energy_balance.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "time_s",
                    "stored_energy_J",
                    "neumann_energy_J",
                    "volume_energy_J",
                    "robin_loss_J",
                    "residual_J",
                    "step_power_residual_W",
                ]
            )
            power = [None, *balance.step_power_residual]
            writer.writerows(
                zip(
                    balance.times,
                    balance.stored_energy,
                    balance.neumann_energy,
                    balance.volume_energy,
                    balance.robin_loss,
                    balance.residual,
                    power,
                    strict=True,
                )
            )
        paths.append(path)
    return paths


def _run(args: argparse.Namespace) -> None:
    requested = _configuration(args)
    # Backward Euler energy integration needs every time layer.
    c = (
        requested
        if args.no_energy_balance
        else replace(requested, output=replace(requested.output, save_interval=requested.time.step))
    )
    velocity = CirculationVelocity.from_config(c)
    result = solve_transient(c, velocity=velocity, use_ilu=not args.no_ilu)
    balance = None if args.no_energy_balance else energy_balance(result)
    system = result.system
    matrix = matrix_statistics(system.system_matrix)
    condition = (
        None
        if args.condition == "none"
        else condition_numbers(system.system_matrix, exact_two_norm=args.condition == "exact")
    )
    # A nonnegative source and inward bottom flux imply a conservative lower bound.
    lower = (
        None
        if c.source_value < 0
        else min(
            c.initial_temperature,
            c.boundary.wall.ambient_temperature,
            c.boundary.top.ambient_temperature,
        )
    )
    bounds = temperature_bounds(result, lower=lower) if lower is not None else None
    root = c.output.directory
    root.mkdir(parents=True, exist_ok=True)
    paths = _write_data(result, root, balance)
    if not args.no_plots:
        paths.extend(
            export_visualizations(
                result,
                velocity,
                root,
                balance=balance,
                animation=not args.no_animation,
                lower=lower,
            )
        )
    summary_path = root / "summary.json"
    paths.append(summary_path)
    last = result.statistics[-1]
    summary = {
        "config_path": str(args.config.resolve()),
        "configuration": asdict(c),
        "requested_save_interval_s": requested.output.save_interval,
        "method": result.method,
        "uses_ilu": result.uses_ilu,
        "steps": result.step_count,
        "nodes": system.mesh.node_count,
        "elements": system.mesh.element_count,
        "saved_layers": len(result.times),
        "final_statistics": asdict(last),
        "max_relative_residual": max(s.relative_residual for s in result.statistics),
        "temperature_lower_bound_C": lower,
        "temperature_bounds": None if bounds is None else asdict(bounds),
        "matrix": asdict(matrix),
        "condition_numbers": None if condition is None else asdict(condition),
        "peclet": asdict(peclet_statistics(system.peclet)),
        "energy_balance": None
        if balance is None
        else {
            "stored_energy_J": float(balance.stored_energy[-1]),
            "neumann_energy_J": float(balance.neumann_energy[-1]),
            "volume_energy_J": float(balance.volume_energy[-1]),
            "robin_loss_J": float(balance.robin_loss[-1]),
            "residual_J": float(balance.residual[-1]),
            "max_power_residual_W": balance.max_power_residual,
        },
        "timings_s": {
            "assembly": result.assembly_seconds,
            "linear_setup": result.setup_seconds,
            "solve_total": result.elapsed_seconds,
        },
        "files": [p.name for p in paths],
    }
    # JSON has no Infinity literal; make a nonfinite condition estimate explicit.
    if condition is not None:
        summary["condition_numbers"] = {
            k: v if v is None or math.isfinite(v) else "infinity"
            for k, v in asdict(condition).items()
        }
    summary_path.write_text(
        json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Nodes: {system.mesh.node_count}; elements: {system.mesh.element_count}")
    print(f"Steps: {result.step_count}; saved layers: {len(result.times)}")
    print(f"Method: {result.method}; ILU: {result.uses_ilu}; SUPG: {c.stabilization == 'supg'}")
    print(
        f"Final min/mean/max (C): {last.minimum_temperature:.6f} / "
        f"{last.mean_temperature:.6f} / {last.maximum_temperature:.6f}"
    )
    print(f"Max relative residual: {summary['max_relative_residual']:.6e}")
    if bounds is not None and bounds.undershoot > 1e-10:
        print(f"WARNING: temperature undershoot = {bounds.undershoot:.6f} C")
    if balance is not None:
        print(f"Energy residual (J): {balance.residual[-1]:.6e}")
    print(f"Solve time (s, excluding exports): {result.elapsed_seconds:.6f}")
    print(f"Output: {root.resolve()}")
    print(f"Files written: {len(paths)}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
