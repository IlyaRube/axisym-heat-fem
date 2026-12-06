import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from axisym_heat_fem.config import MeshConfig, ProblemConfig, TimeConfig, load_config
from axisym_heat_fem.linear_solver import LinearSolveError
from axisym_heat_fem.solver import TimeStepError, solve_transient

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


@pytest.fixture(scope="module")
def physical() -> ProblemConfig:
    return load_config(CONFIG_PATH)


@pytest.fixture
def small(physical: ProblemConfig) -> ProblemConfig:
    return replace(
        physical,
        mesh=MeshConfig(3, 4),
        time=TimeConfig(0, 4, 1),
        output=replace(physical.output, save_interval=2),
    )


def insulated(config: ProblemConfig) -> ProblemConfig:
    boundary = config.boundary
    return replace(
        config,
        boundary=replace(
            boundary,
            heating_power=0,
            wall=replace(boundary.wall, heat_transfer_coefficient=0),
            top=replace(boundary.top, heat_transfer_coefficient=0),
        ),
    )


@pytest.mark.parametrize("method", ["direct", "gmres", "bicgstab"])
def test_equilibrium(small: ProblemConfig, method: str) -> None:
    config = replace(
        small,
        boundary=replace(small.boundary, heating_power=0),
        linear_solver=replace(small.linear_solver, method=method),
    )
    result = solve_transient(config)
    np.testing.assert_allclose(result.temperatures, 20, atol=1e-9, rtol=0)
    assert result.step_count == 4
    assert result.method == method
    assert result.uses_ilu == (method != "direct")
    assert all(s.mean_temperature == pytest.approx(20) for s in result.statistics)


def test_exact_uniform_heating(small: ProblemConfig) -> None:
    config = insulated(small)
    c = config.material.volumetric_heat_capacity
    result = solve_transient(config, source=0.25 * c)
    expected = 20 + 0.25 * result.times[:, None]
    np.testing.assert_allclose(
        result.temperatures,
        np.broadcast_to(expected, result.temperatures.shape),
        atol=1e-10,
        rtol=0,
    )


def test_time_dependent_source(small: ProblemConfig) -> None:
    config = insulated(small)
    c = config.material.volumetric_heat_capacity
    result = solve_transient(config, source=lambda p, t: 0.1 * c * t)
    for step in result.statistics:
        # Backward Euler uses the source at the new time, not the old time.
        expected = 20 + 0.1 * step.step * (step.step + 1) / 2
        assert step.mean_temperature == pytest.approx(expected, abs=1e-10)


def test_stationary_linear_field(small: ProblemConfig) -> None:
    config = insulated(replace(small, max_speed=0))
    alpha = 10.0
    conductivity = config.material.thermal_conductivity
    slope = -3.0
    ambient = 20 + slope * config.geometry.height + conductivity * slope / alpha
    config = replace(
        config,
        boundary=replace(
            config.boundary, top=replace(config.boundary.top, heat_transfer_coefficient=alpha)
        ),
    )
    result = solve_transient(
        config,
        initial=lambda p: 20 + slope * p[:, 1],
        bottom_flux=-conductivity * slope,
        top_ambient=ambient,
    )
    expected = 20 + slope * result.system.mesh.nodes[:, 1]
    np.testing.assert_allclose(
        result.temperatures, np.broadcast_to(expected, result.temperatures.shape), atol=1e-10
    )


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (2, [0, 2, 4]),
        (1.5, [0, 2, 3, 4]),
        (10, [0, 4]),
        (0.25, [0, 1, 2, 3, 4]),
    ],
)
def test_snapshot_schedule(small: ProblemConfig, interval: float, expected: list[int]) -> None:
    result = solve_transient(replace(small, output=replace(small.output, save_interval=interval)))
    np.testing.assert_array_equal(result.times, expected)
    assert result.temperatures.shape == (len(expected), result.system.mesh.node_count)
    assert not result.times.flags.writeable
    assert not result.temperatures.flags.writeable
    assert [s.step for s in result.statistics] == [1, 2, 3, 4]


def test_fractional_time_and_nonzero_start(small: ProblemConfig) -> None:
    config = replace(
        small, time=TimeConfig(2, 2.6, 0.1), output=replace(small.output, save_interval=0.2)
    )
    result = solve_transient(config)
    np.testing.assert_allclose(result.times, [2, 2.2, 2.4, 2.6], atol=1e-14)
    assert result.times[-1] == config.time.end
    assert result.step_count == 6


def test_initial_array(small: ProblemConfig) -> None:
    values = np.linspace(20, 21, small.mesh.node_count)
    original = values.copy()
    result = solve_transient(small, initial=values)
    np.testing.assert_array_equal(result.temperatures[0], original)
    np.testing.assert_array_equal(values, original)
    values[:] = 0
    np.testing.assert_array_equal(result.temperatures[0], original)


@pytest.mark.parametrize("initial", [np.nan, [1, 2], 1 + 2j, np.inf])
def test_invalid_initial(small: ProblemConfig, initial: object) -> None:
    with pytest.raises(ValueError, match="Initial temperature"):
        solve_transient(small, initial=initial)


@pytest.mark.parametrize(
    "time",
    [
        TimeConfig(0, 4, 0),
        TimeConfig(0, 4, 3),
        TimeConfig(0, np.inf, 1),
        TimeConfig(0, 0.000000001, 1),
    ],
)
def test_invalid_time(small: ProblemConfig, time: TimeConfig) -> None:
    with pytest.raises(ValueError):
        solve_transient(replace(small, time=time))


def test_invalid_interval(small: ProblemConfig) -> None:
    with pytest.raises(ValueError):
        solve_transient(replace(small, output=replace(small.output, save_interval=0)))


def test_factorization_once(small: ProblemConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    from axisym_heat_fem import solver as module

    real_solver = module.LinearSolver
    calls = []

    def factory(*args, **kwargs):
        calls.append(1)
        return real_solver(*args, **kwargs)

    monkeypatch.setattr(module, "LinearSolver", factory)
    result = solve_transient(small)
    assert len(calls) == 1
    assert result.step_count == 4


def test_failure_has_step_context(small: ProblemConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    from axisym_heat_fem import solver as module

    def fail(*args, **kwargs):
        raise LinearSolveError("test failure")

    monkeypatch.setattr(module.LinearSolver, "solve", fail)
    with pytest.raises(TimeStepError) as error:
        solve_transient(small)
    assert error.value.step == 1
    assert error.value.time == 1
    assert isinstance(error.value.__cause__, LinearSolveError)


@pytest.mark.parametrize("method", ["gmres", "bicgstab"])
def test_iterative_against_direct(small: ProblemConfig, method: str) -> None:
    direct = solve_transient(small)
    config = replace(small, linear_solver=replace(small.linear_solver, method=method))
    iterative = solve_transient(config)
    np.testing.assert_allclose(iterative.temperatures, direct.temperatures, atol=1e-6, rtol=0)
    assert all(s.relative_residual <= 1e-10 for s in iterative.statistics)


def test_first_step_against_independent_solver(small: ProblemConfig) -> None:
    result = solve_transient(replace(small, output=replace(small.output, save_interval=1)))
    system = result.system
    rhs = system.effective_mass @ result.temperatures[0] / system.time_step + system.load_vector(1)
    expected = spsolve(system.system_matrix, rhs)
    np.testing.assert_allclose(result.temperatures[1], expected, atol=1e-11, rtol=0)


def test_physical_full_interval(physical: ProblemConfig) -> None:
    result = solve_transient(physical)
    assert result.step_count == 600
    np.testing.assert_array_equal(result.times, np.arange(0, 601, 60))
    assert result.temperatures.shape == (11, 651)
    assert np.isfinite(result.temperatures).all()
    assert max(s.relative_residual for s in result.statistics) < 1e-12
    assert result.statistics[0].minimum_temperature == pytest.approx(19.7530761608)
    # The stored sensible energy is positive and less than the supplied heat.
    heat_capacity = physical.mass * physical.material.specific_heat
    final_energy = heat_capacity * (result.statistics[-1].mean_temperature - 20)
    assert 0 < final_energy < physical.boundary.heating_power * physical.time.end
    assert result.statistics[-1].mean_temperature > 20
    assert result.assembly_seconds >= 0
    assert result.setup_seconds >= 0
    assert math.isfinite(result.elapsed_seconds)


def test_discrete_energy_balance(physical: ProblemConfig) -> None:
    config = replace(physical, output=replace(physical.output, save_interval=1))
    result = solve_transient(config)
    system = result.system
    previous = result.temperatures[:-1]
    current = result.temperatures[1:]
    weights = np.asarray(system.mass.sum(axis=0)).ravel()
    stored_power = 2 * math.pi * ((current - previous) @ weights) / system.time_step
    loads = system.load_components()
    losses = 2 * math.pi * ((system.robin @ current.T).sum(axis=0) - loads.robin.sum())
    supplied_power = 2 * math.pi * (loads.neumann + loads.volume).sum()
    np.testing.assert_allclose(stored_power + losses, supplied_power, atol=1e-8, rtol=0)
