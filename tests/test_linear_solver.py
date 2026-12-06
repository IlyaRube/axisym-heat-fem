"""Linear solver tests for synthetic and assembled FEM operators."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from axisym_heat_fem.assembly import assemble_system
from axisym_heat_fem.config import LinearSolverConfig, load_config
from axisym_heat_fem.linear_solver import LinearSolveError, LinearSolver

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"
SETTINGS = LinearSolverConfig("direct", 1e-10, 1e-12, 2000)


@pytest.fixture
def matrix():
    return diags([-np.ones(19), np.full(20, 4.0), -2 * np.ones(19)], [-1, 0, 1], format="csr")


@pytest.mark.parametrize("method", ["direct", "gmres", "bicgstab"])
@pytest.mark.parametrize("use_ilu", [False, True])
def test_known_solution(matrix, method, use_ilu):
    expected = np.linspace(-1, 2, matrix.shape[0])
    rhs = matrix @ expected
    solver = LinearSolver(matrix, replace(SETTINGS, method=method), use_ilu=use_ilu)
    result = solver.solve(rhs)
    assert result.converged and result.info == 0
    assert result.residual_norm <= result.tolerance
    assert result.relative_residual == pytest.approx(
        np.linalg.norm(rhs - matrix @ result.solution) / np.linalg.norm(rhs)
    )
    np.testing.assert_allclose(result.solution, expected, rtol=1e-8, atol=1e-9)
    assert solver.method == method
    assert solver.uses_ilu == (use_ilu and method != "direct")
    assert result.iterations >= 0
    assert result.elapsed_seconds >= 0 and solver.setup_seconds >= 0
    assert not result.solution.flags.writeable


@pytest.mark.parametrize("method", ["direct", "gmres", "bicgstab"])
def test_repeated_rhs(matrix, method):
    solver = LinearSolver(matrix, replace(SETTINGS, method=method))
    for value in (1.0, -2.0, 3.0):
        expected = np.full(matrix.shape[0], value)
        result = solver.solve(matrix @ expected, x0=np.zeros_like(expected))
        np.testing.assert_allclose(result.solution, expected, atol=1e-9)


@pytest.mark.parametrize("method", ["direct", "gmres", "bicgstab"])
def test_zero_rhs(matrix, method):
    solver = LinearSolver(matrix, replace(SETTINGS, method=method))
    result = solver.solve(np.zeros(matrix.shape[0]), x0=np.ones(matrix.shape[0]))
    assert result.converged
    assert result.residual_norm == result.relative_residual == 0.0
    np.testing.assert_array_equal(result.solution, 0.0)


def test_snapshot_of_matrix(matrix):
    solver = LinearSolver(matrix, SETTINGS)
    rhs = matrix @ np.ones(matrix.shape[0])
    matrix.data[:] = 0
    np.testing.assert_allclose(solver.solve(rhs).solution, 1.0)


@pytest.mark.parametrize("method", ["gmres", "bicgstab"])
def test_iteration_limit(matrix, method):
    settings = replace(SETTINGS, method=method, max_iterations=1, relative_tolerance=1e-14)
    solver = LinearSolver(matrix, settings, use_ilu=False)
    rhs = np.arange(1.0, 21.0)
    result = solver.solve(rhs, raise_on_failure=False)
    assert not result.converged and result.info != 0
    assert result.iterations <= 1
    assert result.residual_norm > result.tolerance
    with pytest.raises(LinearSolveError) as exc:
        solver.solve(rhs)
    assert exc.value.result is not None
    assert not exc.value.result.converged


def test_singular_factorization():
    singular = csr_matrix([[1.0, 0.0], [0.0, 0.0]])
    for method in ("direct", "gmres"):
        with pytest.raises(LinearSolveError, match="factorization"):
            LinearSolver(singular, replace(SETTINGS, method=method))


@pytest.mark.parametrize(
    "matrix",
    [np.eye(2), csr_matrix((2, 3)), csr_matrix((0, 0)), csr_matrix([[np.nan]]), csr_matrix([[1j]])],
)
def test_invalid_matrix(matrix):
    with pytest.raises(ValueError):
        LinearSolver(matrix, SETTINGS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "cg"},
        {"method": "unknown"},
        {"relative_tolerance": 0},
        {"relative_tolerance": np.nan},
        {"absolute_tolerance": -1},
        {"max_iterations": 0},
        {"max_iterations": True},
    ],
)
def test_invalid_settings(matrix, kwargs):
    with pytest.raises(ValueError):
        LinearSolver(matrix, replace(SETTINGS, **kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_ilu": 1},
        {"ilu_drop_tol": -1},
        {"ilu_fill_factor": 0.5},
        {"gmres_restart": 0},
    ],
)
def test_invalid_options(matrix, kwargs):
    with pytest.raises(ValueError):
        LinearSolver(matrix, SETTINGS, **kwargs)


@pytest.mark.parametrize("rhs", [1.0, [1.0], np.full(20, np.inf), np.full(20, 1j)])
def test_invalid_rhs(matrix, rhs):
    solver = LinearSolver(matrix, SETTINGS)
    with pytest.raises(ValueError):
        solver.solve(rhs)


def test_invalid_initial_guess(matrix):
    solver = LinearSolver(matrix, SETTINGS)
    with pytest.raises(ValueError, match="Initial guess"):
        solver.solve(np.ones(20), x0=np.ones(21))


def test_physical_first_step():
    config = load_config(CONFIG_PATH)
    system = assemble_system(config)
    matrix = system.system_matrix
    initial = np.full(system.mesh.node_count, config.initial_temperature)
    rhs = system.effective_mass @ initial / system.time_step + system.load_vector(1.0)
    direct = LinearSolver(matrix, config.linear_solver).solve(rhs)
    for method in ("gmres", "bicgstab"):
        settings = replace(config.linear_solver, method=method)
        for use_ilu in (False, True):
            result = LinearSolver(matrix, settings, use_ilu=use_ilu).solve(rhs, x0=initial)
            assert result.converged
            # The residual tolerance does not directly bound nodal temperature errors.
            np.testing.assert_allclose(result.solution, direct.solution, rtol=0, atol=1e-4)


def test_independent_residual_check(matrix, monkeypatch):
    import axisym_heat_fem.linear_solver as module

    def false_success(*args, **kwargs):
        return np.zeros(matrix.shape[0]), 0

    monkeypatch.setattr(module, "gmres", false_success)
    solver = LinearSolver(matrix, replace(SETTINGS, method="gmres"), use_ilu=False)
    result = solver.solve(np.ones(matrix.shape[0]), raise_on_failure=False)
    assert result.info == 0
    assert not result.converged
    assert result.residual_norm > result.tolerance


def test_residual_overflow(matrix):
    solver = LinearSolver(matrix, SETTINGS)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="overflow"):
        solver.solve(np.full(matrix.shape[0], 1e308))
