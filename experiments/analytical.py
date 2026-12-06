"""Manufactured solutions for the complete axisymmetric heat equation."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from axisym_heat_fem.config import (
    BoundaryConfig,
    GeometryConfig,
    LinearSolverConfig,
    MaterialConfig,
    MeshConfig,
    OutputConfig,
    ProblemConfig,
    RobinConfig,
    TimeConfig,
)
from axisym_heat_fem.diagnostics import ErrorNorms, error_norms
from axisym_heat_fem.solver import TransientResult, solve_transient
from axisym_heat_fem.velocity import CirculationVelocity

CASES = ("constant", "linear", "stationary", "temporal", "convection_none", "convection_supg")


@dataclass(frozen=True, slots=True)
class ManufacturedCase:
    """u = 20 + ar*r^2 + az*z^2 + bz*z + bt*t + at*t^2."""

    name: str
    config: ProblemConfig
    ar: float = 0.0
    az: float = 0.0
    bz: float = 0.0
    bt: float = 0.0
    at: float = 0.0

    def exact(self, points: np.ndarray, time: float) -> np.ndarray:
        r, z = points.T
        return (
            20.0
            + self.ar * r**2
            + self.az * z**2
            + self.bz * z
            + self.bt * time
            + self.at * time**2
        )

    def initial(self, points: np.ndarray) -> np.ndarray:
        return self.exact(points, self.config.time.start)

    def source(self, points: np.ndarray, time: float) -> np.ndarray:
        r, z = points.T
        material = self.config.material
        velocity = CirculationVelocity.from_config(self.config)(points)
        vr, vz = velocity.T
        advection = 2 * self.ar * r * vr + (2 * self.az * z + self.bz) * vz
        return material.volumetric_heat_capacity * (
            self.bt + 2 * self.at * time + advection
        ) - material.thermal_conductivity * (4 * self.ar + 2 * self.az)

    @property
    def bottom_flux(self) -> float:
        return -self.config.material.thermal_conductivity * self.bz

    def wall_ambient(self, points: np.ndarray, time: float) -> np.ndarray:
        alpha = self.config.boundary.wall.heat_transfer_coefficient
        if alpha == 0:
            return self.exact(points, time)
        derivative = 2 * self.ar * self.config.geometry.radius
        return (
            self.exact(points, time)
            + self.config.material.thermal_conductivity * derivative / alpha
        )

    def top_ambient(self, points: np.ndarray, time: float) -> np.ndarray:
        alpha = self.config.boundary.top.heat_transfer_coefficient
        if alpha == 0:
            return self.exact(points, time)
        derivative = 2 * self.az * self.config.geometry.height + self.bz
        return (
            self.exact(points, time)
            + self.config.material.thermal_conductivity * derivative / alpha
        )


def make_case(name: str, nr: int = 8, nz: int = 12, dt: float = 0.25) -> ManufacturedCase:
    """Synthetic coefficients, independent of the physical water configuration."""
    if name not in CASES:
        raise ValueError(f"Unknown manufactured case: {name}")
    if type(nr) is not int or type(nz) is not int or min(nr, nz) < 1:
        raise ValueError("Mesh divisions must be positive integers")
    if not math.isfinite(dt) or not 0 < dt <= 1:
        raise ValueError("Time step must be positive and no larger than one")
    ratio = 1 / dt
    if not math.isfinite(ratio) or not math.isclose(ratio, round(ratio), abs_tol=1e-8, rel_tol=0):
        raise ValueError("The time interval [0, 1] must contain an integer number of steps")
    flow = name.startswith("convection") or name == "constant"
    alpha = 0.0 if name == "temporal" else 0.7
    config = ProblemConfig(
        geometry=GeometryConfig(1.0, 1.5),
        material=MaterialConfig(0.1, 1.0, 1.0),
        boundary=BoundaryConfig(0.0, RobinConfig(alpha, 20.0), RobinConfig(alpha, 20.0)),
        mesh=MeshConfig(nr, nz),
        time=TimeConfig(0.0, 1.0, dt),
        linear_solver=LinearSolverConfig("direct", 1e-10, 1e-12, 2000),
        output=OutputConfig(Path("results/analytical"), dt),
        initial_temperature=20.0,
        source_value=0.0,
        max_speed=2.0 if flow else 0.0,
        quadrature_order=6,
        stabilization="supg" if name in {"constant", "convection_supg"} else "none",
    )
    if name == "constant":
        return ManufacturedCase(name, config)
    if name == "linear":
        return ManufacturedCase(name, config, bz=1.0)
    if name == "temporal":
        return ManufacturedCase(name, config, at=1.0)
    return ManufacturedCase(name, config, ar=1.0, az=1.0, bz=1.0, bt=0.4 if flow else 0.0)


def run_case(case: ManufacturedCase) -> tuple[TransientResult, ErrorNorms]:
    result = solve_transient(
        case.config,
        initial=case.initial,
        source=case.source,
        bottom_flux=case.bottom_flux,
        wall_ambient=case.wall_ambient,
        top_ambient=case.top_ambient,
    )
    error = error_norms(
        result.system.mesh, result.final_temperature, case.exact, float(result.times[-1])
    )
    return result, error


def result_row(case: ManufacturedCase, result: TransientResult, error: ErrorNorms) -> dict:
    config = case.config
    return {
        "case": case.name,
        "radius_m": config.geometry.radius,
        "height_m": config.geometry.height,
        "thermal_conductivity": config.material.thermal_conductivity,
        "density": config.material.density,
        "specific_heat": config.material.specific_heat,
        "wall_alpha": config.boundary.wall.heat_transfer_coefficient,
        "top_alpha": config.boundary.top.heat_transfer_coefficient,
        "end_time": config.time.end,
        "ar": case.ar,
        "az": case.az,
        "bz": case.bz,
        "bt": case.bt,
        "at": case.at,
        "nr": config.mesh.radial_divisions,
        "nz": config.mesh.vertical_divisions,
        "nodes": result.system.mesh.node_count,
        "elements": result.system.mesh.element_count,
        "h": math.hypot(result.system.mesh.radial_step, result.system.mesh.vertical_step),
        "dt": config.time.step,
        "steps": result.step_count,
        "max_speed": config.max_speed,
        "stabilization": config.stabilization,
        **asdict(error),
        "max_peclet": float(result.system.peclet.max()),
        "max_relative_residual": max(s.relative_residual for s in result.statistics),
        "solve_seconds": result.elapsed_seconds,
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/analytical"))
    args = parser.parse_args()
    rows = []
    for name in CASES:
        case = make_case(name)
        result, error = run_case(case)
        row = result_row(case, result, error)
        rows.append(row)
        print(
            f"{name:17s} L2={error.l2:.8e} RMSE={error.volume_rmse:.8e} "
            f"nodal max={error.nodal_linf:.8e}"
        )
        np_path = args.output / f"{name}.npz"
        np_path.parent.mkdir(parents=True, exist_ok=True)
        mesh = result.system.mesh
        np.savez_compressed(
            np_path,
            nodes=mesh.nodes,
            elements=mesh.elements,
            times=result.times,
            temperatures=result.temperatures,
            exact_final=case.exact(mesh.nodes, float(result.times[-1])),
        )
    write_rows(args.output / "analytical.csv", rows)
    (args.output / "analytical.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
