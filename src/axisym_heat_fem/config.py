"""Read and validate the axisymmetric heat transfer configuration."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Invalid or unreadable problem configuration."""


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    radius: float
    height: float

    @property
    def bottom_area(self) -> float:
        return math.pi * self.radius**2

    @property
    def volume(self) -> float:
        return self.bottom_area * self.height


@dataclass(frozen=True, slots=True)
class MaterialConfig:
    thermal_conductivity: float
    density: float
    specific_heat: float

    @property
    def volumetric_heat_capacity(self) -> float:
        return self.density * self.specific_heat

    @property
    def thermal_diffusivity(self) -> float:
        return self.thermal_conductivity / self.volumetric_heat_capacity


@dataclass(frozen=True, slots=True)
class RobinConfig:
    heat_transfer_coefficient: float
    ambient_temperature: float


@dataclass(frozen=True, slots=True)
class BoundaryConfig:
    heating_power: float
    wall: RobinConfig
    top: RobinConfig


@dataclass(frozen=True, slots=True)
class MeshConfig:
    radial_divisions: int
    vertical_divisions: int

    @property
    def node_count(self) -> int:
        return (self.radial_divisions + 1) * (self.vertical_divisions + 1)

    @property
    def element_count(self) -> int:
        return 2 * self.radial_divisions * self.vertical_divisions


@dataclass(frozen=True, slots=True)
class TimeConfig:
    start: float
    end: float
    step: float

    @property
    def steps(self) -> int:
        return round((self.end - self.start) / self.step)


@dataclass(frozen=True, slots=True)
class LinearSolverConfig:
    method: str
    relative_tolerance: float
    absolute_tolerance: float
    max_iterations: int


@dataclass(frozen=True, slots=True)
class OutputConfig:
    directory: Path
    save_interval: float


@dataclass(frozen=True, slots=True)
class ProblemConfig:
    geometry: GeometryConfig
    material: MaterialConfig
    boundary: BoundaryConfig
    mesh: MeshConfig
    time: TimeConfig
    linear_solver: LinearSolverConfig
    output: OutputConfig
    initial_temperature: float
    source_value: float
    max_speed: float
    quadrature_order: int
    stabilization: str

    @property
    def heating_flux(self) -> float:
        return self.boundary.heating_power / self.geometry.bottom_area

    @property
    def mass(self) -> float:
        return self.material.density * self.geometry.volume


def _get(data: dict[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ConfigError(f"Missing configuration key: {key}")
        value = value[part]
    return value


def _number(data: dict[str, Any], key: str) -> float:
    value = _get(data, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{key} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{key} must be a finite number") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{key} must be a finite number")
    return result


def _positive(data: dict[str, Any], key: str) -> float:
    value = _number(data, key)
    if value <= 0:
        raise ConfigError(f"{key} must be positive")
    return value


def _nonnegative(data: dict[str, Any], key: str) -> float:
    value = _number(data, key)
    if value < 0:
        raise ConfigError(f"{key} must be nonnegative")
    return value


def _integer(data: dict[str, Any], key: str, minimum: int = 1) -> int:
    value = _get(data, key)
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{key} must be an integer >= {minimum}")
    return value


def _text(data: dict[str, Any], key: str) -> str:
    value = _get(data, key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a nonempty string")
    return value


def _choice(data: dict[str, Any], key: str, *allowed: str) -> str:
    value = _text(data, key)
    if value not in allowed:
        raise ConfigError(f"{key} must be one of: {', '.join(allowed)}")
    return value


def _robin(data: dict[str, Any], key: str) -> RobinConfig:
    _choice(data, f"{key}.type", "robin")
    return RobinConfig(
        heat_transfer_coefficient=_nonnegative(data, f"{key}.heat_transfer_coefficient"),
        ambient_temperature=_number(data, f"{key}.ambient_temperature"),
    )


def load_config(path: str | Path) -> ProblemConfig:
    """Load a TOML file and validate the supported problem parameters."""
    path = Path(path)
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read configuration {path}: {exc}") from exc

    geometry = GeometryConfig(
        radius=_positive(data, "geometry.radius"),
        height=_positive(data, "geometry.height"),
    )
    material = MaterialConfig(
        thermal_conductivity=_positive(data, "material.thermal_conductivity"),
        density=_positive(data, "material.density"),
        specific_heat=_positive(data, "material.specific_heat"),
    )

    _choice(data, "boundary.bottom.type", "neumann")
    _choice(data, "boundary.axis.type", "symmetry")
    boundary = BoundaryConfig(
        heating_power=_nonnegative(data, "boundary.bottom.heating_power"),
        wall=_robin(data, "boundary.wall"),
        top=_robin(data, "boundary.top"),
    )
    mesh = MeshConfig(
        radial_divisions=_integer(data, "mesh.radial_divisions"),
        vertical_divisions=_integer(data, "mesh.vertical_divisions"),
    )
    time = TimeConfig(
        start=_nonnegative(data, "time.start"),
        end=_number(data, "time.end"),
        step=_positive(data, "time.step"),
    )
    if time.end <= time.start:
        raise ConfigError("time.end must be greater than time.start")
    ratio = (time.end - time.start) / time.step
    if not math.isfinite(ratio) or ratio < 0.5:
        raise ConfigError("time interval must contain a positive integer number of steps")
    if not math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1e-8):
        raise ConfigError("time interval must contain a positive integer number of steps")

    linear_solver = LinearSolverConfig(
        method=_choice(data, "linear_solver.method", "direct", "gmres", "bicgstab", "cg"),
        relative_tolerance=_positive(data, "linear_solver.relative_tolerance"),
        absolute_tolerance=_nonnegative(data, "linear_solver.absolute_tolerance"),
        max_iterations=_integer(data, "linear_solver.max_iterations"),
    )
    output = OutputConfig(
        directory=Path(_text(data, "output.directory")),
        save_interval=_positive(data, "output.save_interval"),
    )
    _choice(data, "velocity.type", "circulation")
    _choice(data, "fem.element", "P1")

    return ProblemConfig(
        geometry=geometry,
        material=material,
        boundary=boundary,
        mesh=mesh,
        time=time,
        linear_solver=linear_solver,
        output=output,
        initial_temperature=_number(data, "initial.temperature"),
        source_value=_number(data, "source.value"),
        max_speed=_nonnegative(data, "velocity.max_speed"),
        quadrature_order=_integer(data, "fem.quadrature_order", minimum=2),
        stabilization=_choice(data, "stabilization.method", "none", "supg"),
    )
