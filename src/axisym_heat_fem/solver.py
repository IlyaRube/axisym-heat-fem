"""Fixed-step backward Euler integration of the axisymmetric FEM system."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray

from axisym_heat_fem.assembly import GlobalSystem, assemble_system
from axisym_heat_fem.boundary import BoundaryField
from axisym_heat_fem.config import ProblemConfig
from axisym_heat_fem.elements import SourceField, VelocityField
from axisym_heat_fem.linear_solver import LinearSolveError, LinearSolver

FloatArray = NDArray[np.float64]
InitialField = ArrayLike | Callable[[FloatArray], ArrayLike]


@dataclass(frozen=True, slots=True)
class StepStatistics:
    """Diagnostics of one successfully completed time step."""

    step: int
    time: float
    minimum_temperature: float
    maximum_temperature: float
    mean_temperature: float
    iterations: int
    residual_norm: float
    relative_residual: float
    solve_seconds: float


@dataclass(frozen=True, slots=True)
class TransientResult:
    """Saved fields and statistics of every completed step, including mesh data."""

    system: GlobalSystem
    times: FloatArray
    temperatures: FloatArray
    statistics: tuple[StepStatistics, ...]
    method: str
    uses_ilu: bool
    assembly_seconds: float
    setup_seconds: float
    elapsed_seconds: float

    @property
    def final_temperature(self) -> FloatArray:
        return self.temperatures[-1]

    @property
    def step_count(self) -> int:
        return len(self.statistics)


class TimeStepError(RuntimeError):
    """A linear solve failed; no invalid temperature is accepted."""

    def __init__(self, step: int, time: float):
        super().__init__(f"Linear solve failed at step {step}, t={time:.12g}")
        self.step = step
        self.time = time


def _time_parameters(config: ProblemConfig) -> tuple[int, float]:
    start, end, dt = config.time.start, config.time.end, config.time.step
    interval = config.output.save_interval
    if not all(math.isfinite(x) for x in (start, end, dt, interval)):
        raise ValueError("Time parameters must be finite")
    if start < 0 or end <= start or dt <= 0 or interval <= 0:
        raise ValueError("Invalid time interval, step or save interval")
    ratio = (end - start) / dt
    if not math.isfinite(ratio) or not math.isclose(ratio, round(ratio), abs_tol=1e-8, rel_tol=0):
        raise ValueError("Time interval must contain an integer number of steps")
    count = round(ratio)
    if count < 1 or start + dt <= start:
        raise ValueError("Time step must advance time")
    return count, interval


def _initial_values(system: GlobalSystem, initial: InitialField) -> FloatArray:
    values = initial(system.mesh.nodes) if callable(initial) else initial
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError("Initial temperature must be real")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(system.mesh.node_count, float(array))
    if array.shape != (system.mesh.node_count,) or not np.isfinite(array).all():
        raise ValueError("Initial temperature must be finite and scalar or one value per node")
    return array.copy()


def solve_transient(
    config: ProblemConfig,
    *,
    initial: InitialField | None = None,
    velocity: VelocityField | None = None,
    source: SourceField | None = None,
    bottom_flux: BoundaryField | None = None,
    wall_ambient: BoundaryField | None = None,
    top_ambient: BoundaryField | None = None,
    use_ilu: bool = True,
    ilu_drop_tol: float = 1e-4,
    ilu_fill_factor: float = 10.0,
    gmres_restart: int = 50,
) -> TransientResult:
    """Assemble and factorize once, then solve on every fixed time layer.

    Save the initial and final fields and the first available layer at or after
    each requested output interval (without interpolating or duplicating layers).
    Statistics refer to every completed step, not just saved snapshots.
    Initial data can be a scalar, a nodal vector, or a function of mesh nodes.
    """
    started = perf_counter()
    count, interval = _time_parameters(config)
    assembly_start = perf_counter()
    system = assemble_system(
        config,
        velocity=velocity,
        source=source,
        bottom_flux=bottom_flux,
        wall_ambient=wall_ambient,
        top_ambient=top_ambient,
    )
    dt = system.time_step
    mass_over_dt = system.effective_mass / dt
    matrix = mass_over_dt + system.spatial
    # The physical (not SUPG-modified) mass gives the volume-weighted mean.
    weights = np.asarray(system.mass.sum(axis=0)).ravel()
    total_weight = float(weights.sum())
    assembly_seconds = perf_counter() - assembly_start
    current = _initial_values(system, config.initial_temperature if initial is None else initial)
    solver = LinearSolver(
        matrix,
        config.linear_solver,
        use_ilu=use_ilu,
        ilu_drop_tol=ilu_drop_tol,
        ilu_fill_factor=ilu_fill_factor,
        gmres_restart=gmres_restart,
    )
    start = config.time.start
    times = [start]
    fields = [current.copy()]
    stats = []
    last_bucket = 0
    for step in range(1, count + 1):
        elapsed = step * dt
        time = start + elapsed
        if step == count:
            time = config.time.end
        rhs = mass_over_dt @ current + system.load_vector(time)
        try:
            result = solver.solve(rhs, x0=current)
        except LinearSolveError as exc:
            raise TimeStepError(step, time) from exc
        current = result.solution
        stats.append(
            StepStatistics(
                step,
                time,
                float(current.min()),
                float(current.max()),
                float(weights @ current / total_weight),
                result.iterations,
                result.residual_norm,
                result.relative_residual,
                result.elapsed_seconds,
            )
        )
        if interval <= dt:
            save = True
        else:
            bucket = math.floor((elapsed + min(dt, interval) * 1e-9) / interval)
            save = bucket > last_bucket
            last_bucket = bucket
        if save or step == count:
            times.append(time)
            fields.append(current.copy())
    saved_times = np.asarray(times, dtype=np.float64)
    temperatures = np.stack(fields)
    saved_times.setflags(write=False)
    temperatures.setflags(write=False)
    return TransientResult(
        system,
        saved_times,
        temperatures,
        tuple(stats),
        solver.method,
        solver.uses_ilu,
        assembly_seconds,
        solver.setup_seconds,
        perf_counter() - started,
    )
