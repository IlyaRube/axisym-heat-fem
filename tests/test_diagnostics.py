import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from axisym_heat_fem.config import GeometryConfig, MeshConfig, TimeConfig, load_config
from axisym_heat_fem.diagnostics import (
    condition_numbers,
    convergence_order,
    energy_balance,
    error_norms,
    matrix_statistics,
    peclet_statistics,
    temperature_bounds,
)
from axisym_heat_fem.mesh import generate_mesh
from axisym_heat_fem.solver import solve_transient

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


@pytest.fixture
def mesh():
    return generate_mesh(GeometryConfig(0.1, 0.15), MeshConfig(4, 6))


def test_constant_error(mesh):
    result = error_norms(mesh, np.full(mesh.node_count, 23), 20)
    volume = math.pi * mesh.radius**2 * mesh.height
    assert result.l2 == pytest.approx(3 * math.sqrt(volume))
    assert result.relative_l2 == pytest.approx(0.15)
    assert result.volume_rmse == pytest.approx(3)
    assert result.nodal_linf == pytest.approx(3)
    assert result.quadrature_linf == pytest.approx(3)


def test_exact_linear(mesh):
    def exact(p, t):
        return 2 + 3 * p[:, 0] - 4 * p[:, 1] + t

    result = error_norms(mesh, exact(mesh.nodes, 2), exact, time=2)
    assert result.l2 < 1e-14
    assert result.nodal_linf == 0
    assert result.quadrature_linf < 1e-13


def test_zero_reference(mesh):
    zero = error_norms(mesh, np.zeros(mesh.node_count), 0)
    nonzero = error_norms(mesh, np.ones(mesh.node_count), 0)
    assert zero.relative_l2 == 0
    assert math.isinf(nonzero.relative_l2)


def test_quadratic_interpolation_convergence():
    def exact(p, t):
        return p[:, 0] ** 2 + p[:, 1] ** 2

    errors = []
    for n in (4, 8, 16):
        mesh = generate_mesh(GeometryConfig(0.1, 0.15), MeshConfig(n, n))
        result = error_norms(mesh, exact(mesh.nodes, 0), exact)
        assert result.nodal_linf == 0
        assert result.quadrature_linf > 0
        errors.append(result.l2)
    assert convergence_order(errors[0], errors[1], 0.25, 0.125) == pytest.approx(2)
    assert convergence_order(errors[1], errors[2], 0.125, 0.0625) == pytest.approx(2)


@pytest.mark.parametrize("args", [(0, 1, 2, 1), (1, 1, 1, 2), (1, 1, 1, 1), (1, math.nan, 2, 1)])
def test_invalid_convergence(args):
    with pytest.raises(ValueError):
        convergence_order(*args)


@pytest.mark.parametrize("values", [1, [1, 2], [math.nan], [1j]])
def test_invalid_temperatures(mesh, values):
    with pytest.raises(ValueError):
        error_norms(mesh, values, 20)


def test_invalid_exact_and_time(mesh):
    with pytest.raises(ValueError):
        error_norms(mesh, np.zeros(mesh.node_count), lambda p, t: math.nan)
    with pytest.raises(ValueError):
        error_norms(mesh, np.zeros(mesh.node_count), 0, time=math.inf)


def test_matrix_statistics():
    a = csr_matrix([[1.0, 0], [2, 3]])
    result = matrix_statistics(a)
    assert (result.rows, result.columns, result.nnz) == (2, 2, 3)
    assert result.density == 0.75
    assert result.sparsity == 0.25
    assert result.dense_bytes == 32
    assert result.csr_bytes == a.data.nbytes + a.indices.nbytes + a.indptr.nbytes


def test_diagonal_condition():
    result = condition_numbers(diags([1.0, 2.0, 10.0], format="csr"), exact_two_norm=True)
    assert result.one_norm_estimate == pytest.approx(10)
    assert result.two_norm == pytest.approx(10)


def test_nonsymmetric_condition():
    a = csr_matrix([[3.0, 5.0], [1.0, 2.0]])
    result = condition_numbers(a, exact_two_norm=True)
    assert result.one_norm_estimate == pytest.approx(np.linalg.cond(a.toarray(), p=1))
    assert result.two_norm == pytest.approx(np.linalg.cond(a.toarray(), p=2))
    assert condition_numbers(a).two_norm is None


def test_singular_condition():
    result = condition_numbers(csr_matrix([[1.0, 2], [2, 4]]), exact_two_norm=True)
    assert math.isinf(result.one_norm_estimate)
    assert math.isinf(result.two_norm)


def test_condition_size_limit():
    a = diags([1.0, 2.0], format="csr")
    with pytest.raises(ValueError):
        condition_numbers(a, exact_two_norm=True, dense_limit=1)
    with pytest.raises(ValueError):
        condition_numbers(a, dense_limit=0)
    with pytest.raises(ValueError):
        condition_numbers(csr_matrix([[1.0, 2]]))


@pytest.mark.parametrize("a", [np.eye(2), csr_matrix((0, 0)), csr_matrix([[math.nan]])])
def test_invalid_matrix(a):
    with pytest.raises(ValueError):
        matrix_statistics(a)


def test_peclet():
    result = peclet_statistics([0, 1, 2, 3])
    assert result.minimum == 0
    assert result.maximum == 3
    assert result.mean == 1.5
    assert result.count_above_one == 2
    assert result.fraction_above_one == 0.5


@pytest.mark.parametrize("values", [[], [-1], [math.inf], 1])
def test_invalid_peclet(values):
    with pytest.raises(ValueError):
        peclet_statistics(values)


@pytest.fixture(scope="module")
def physical():
    config = load_config(CONFIG_PATH)
    return solve_transient(replace(config, output=replace(config.output, save_interval=1)))


def test_physical_balance(physical):
    result = energy_balance(physical)
    assert result.neumann_energy[-1] == pytest.approx(60000)
    assert result.volume_energy[-1] == 0
    assert result.robin_loss[-1] > 0
    assert abs(result.residual[-1]) < 1e-6
    assert result.max_power_residual < 1e-7
    assert not result.stored_energy.flags.writeable


def test_bounds(physical):
    bounds = temperature_bounds(physical, lower=20, upper=100)
    assert bounds.minimum == pytest.approx(18.3212615173)
    assert bounds.undershoot == pytest.approx(1.6787384827)
    assert bounds.overshoot == 0
    assert temperature_bounds(physical, lower=20).overshoot is None
    assert temperature_bounds(physical, lower=20, upper=21).overshoot > 0
    with pytest.raises(ValueError):
        temperature_bounds(physical, lower=20, upper=19)


def test_missing_snapshots(physical):
    incomplete = replace(
        physical, times=physical.times[::60], temperatures=physical.temperatures[::60]
    )
    with pytest.raises(ValueError, match="every time layer"):
        energy_balance(incomplete)


def test_uniform_source_balance():
    config = load_config(CONFIG_PATH)
    boundary = replace(
        config.boundary,
        heating_power=0,
        wall=replace(config.boundary.wall, heat_transfer_coefficient=0),
        top=replace(config.boundary.top, heat_transfer_coefficient=0),
    )
    config = replace(
        config,
        mesh=MeshConfig(3, 4),
        time=TimeConfig(0, 4, 1),
        output=replace(config.output, save_interval=1),
        boundary=boundary,
    )
    result = solve_transient(config, source=lambda p, t: 1000 * t)
    balance = energy_balance(result)
    assert balance.volume_energy[-1] == pytest.approx(10000 * config.geometry.volume)
    assert balance.neumann_energy[-1] == 0
    assert balance.robin_loss[-1] == 0
    assert abs(balance.residual[-1]) < 1e-7
