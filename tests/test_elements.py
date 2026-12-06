import math
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.config import MaterialConfig, load_config
from axisym_heat_fem.elements import (
    element_matrices,
    local_convection_matrix,
    local_diffusion_matrix,
    local_mass_matrix,
    local_source_vector,
)
from axisym_heat_fem.mesh import generate_mesh
from axisym_heat_fem.quadrature import triangle_quadrature
from axisym_heat_fem.velocity import CirculationVelocity

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


@pytest.fixture(params=[[[0, 0], [1, 0], [1, 1]], [[2, 1], [4, 2], [3, 4]]])
def basis(request: pytest.FixtureRequest) -> TriangleBasis:
    return TriangleBasis.from_vertices(request.param)


def test_mass_against_quadrature(basis: TriangleBasis) -> None:
    q = triangle_quadrature(basis, radial_weight=True)
    n = basis.evaluate(q.points)
    exact = 3.0 * q.integrate(n[:, :, None] * n[:, None, :])
    matrix = local_mass_matrix(basis, 3.0)
    np.testing.assert_allclose(matrix, exact, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(matrix, matrix.T)
    assert np.min(np.linalg.eigvalsh(matrix)) > 0
    assert matrix.sum() == pytest.approx(3 * basis.area * basis.vertices[:, 0].mean())


def test_diffusion_against_quadrature(basis: TriangleBasis) -> None:
    q = triangle_quadrature(basis, radial_weight=True)
    d = basis.gradients
    matrix = local_diffusion_matrix(basis, 0.6)
    exact = 0.6 * q.weights.sum() * (d @ d.T)
    np.testing.assert_allclose(matrix, exact, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(matrix @ np.ones(3), 0, atol=1e-13)
    assert np.min(np.linalg.eigvalsh(matrix)) >= -1e-13


def test_constant_velocity(basis: TriangleBasis) -> None:
    v = np.array([2.0, -3.0])
    c = 4.0
    r = basis.vertices[:, 0]
    moments = basis.area * (r.sum() + r) / 12
    exact = c * np.outer(moments, basis.gradients @ v)
    matrix = local_convection_matrix(basis, c, lambda p: np.broadcast_to(v, p.shape))
    np.testing.assert_allclose(matrix, exact, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(matrix @ np.ones(3), 0, atol=1e-13)
    assert not np.allclose(matrix, matrix.T)


def test_zero_velocity(basis: TriangleBasis) -> None:
    np.testing.assert_array_equal(local_convection_matrix(basis, 1.0), np.zeros((3, 3)))
    np.testing.assert_array_equal(
        local_convection_matrix(basis, 1.0, np.zeros_like), np.zeros((3, 3))
    )


def test_constant_source(basis: TriangleBasis) -> None:
    q = triangle_quadrature(basis, radial_weight=True)
    n = basis.evaluate(q.points)
    for value in (0.0, 2.5, -4.0):
        actual = local_source_vector(basis, value)
        np.testing.assert_allclose(actual, value * q.integrate(n), atol=1e-13)
        assert actual.sum() == pytest.approx(value * q.weights.sum())
        np.testing.assert_allclose(
            actual,
            local_source_vector(basis, lambda p, t, value=value: value),
            atol=1e-13,
        )


def test_time_dependent_source() -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])

    def source(p, t):
        return t * p[:, 0] + p[:, 1]

    # Integrals of r*(t*r+z)*Ni over r+z<=1, exact monomial moments.
    for t in (0.0, 2.0, 5.0):
        exact = np.array([t / 60 + 1 / 120, t / 20 + 1 / 60, t / 60 + 1 / 60])
        np.testing.assert_allclose(local_source_vector(b, source, t), exact, atol=1e-14)


def test_physical_first_element() -> None:
    c = load_config(CONFIG_PATH)
    m = generate_mesh(c.geometry, c.mesh)
    b = TriangleBasis.from_vertices(m.nodes[m.elements[0]])
    v = CirculationVelocity.from_config(c)
    a = element_matrices(b, c.material, v, c.quadrature_order)
    np.testing.assert_allclose(
        a.mass,
        c.material.volumetric_heat_capacity
        * b.area
        * 0.005
        / 60
        * np.array([[4, 3, 3], [3, 8, 4], [3, 4, 8]]),
        rtol=1e-13,
    )
    np.testing.assert_allclose(a.diffusion, 1e-3 * np.array([[1, -1, 0], [-1, 2, -1], [0, -1, 1]]))
    np.testing.assert_allclose(a.convection @ np.ones(3), 0, atol=1e-13)
    np.testing.assert_allclose(a.spatial, a.diffusion + a.convection)
    np.testing.assert_array_equal(local_source_vector(b, c.source_value), np.zeros(3))


def test_convection_linear_field(basis: TriangleBasis) -> None:
    # A variable velocity and a linear field with exactly representable gradient.
    def velocity(p):
        return np.column_stack((p[:, 0] ** 2, p[:, 1] + 1))

    u = 20 + 2 * basis.vertices[:, 0] - 3 * basis.vertices[:, 1]
    c = 5.0
    expected = local_source_vector(basis, lambda p, t: c * (2 * p[:, 0] ** 2 - 3 * (p[:, 1] + 1)))
    actual = local_convection_matrix(basis, c, velocity) @ u
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_global_conservation_and_skew_symmetry() -> None:
    c = load_config(CONFIG_PATH)
    m = generate_mesh(c.geometry, c.mesh)
    v = CirculationVelocity.from_config(c)
    rows, cols, data = [], [], []
    mass_sum = 0.0
    for e in m.elements:
        b = TriangleBasis.from_vertices(m.nodes[e])
        a = element_matrices(b, c.material, v, c.quadrature_order)
        rows.extend(np.repeat(e, 3))
        cols.extend(np.tile(e, 3))
        data.extend(a.convection.ravel())
        mass_sum += a.mass.sum()
    matrix = coo_matrix((data, (rows, cols)), shape=(m.node_count, m.node_count)).tocsr()
    scale = np.linalg.norm(matrix.data)
    assert scale > 0
    assert np.linalg.norm((matrix + matrix.T).data) / scale < 1e-10
    assert np.linalg.norm(matrix @ np.ones(m.node_count)) / scale < 1e-12
    assert np.linalg.norm(matrix.T @ np.ones(m.node_count)) / scale < 1e-10
    assert 2 * math.pi * mass_sum == pytest.approx(
        c.material.volumetric_heat_capacity * c.geometry.volume, rel=1e-12
    )


def test_quadrature_order_convergence() -> None:
    c = load_config(CONFIG_PATH)
    m = generate_mesh(c.geometry, c.mesh)
    v = CirculationVelocity.from_config(c)
    b = TriangleBasis.from_vertices(m.nodes[m.elements[610]])
    high = local_convection_matrix(b, 1.0, v, 12)
    low = local_convection_matrix(b, 1.0, v, 6)
    np.testing.assert_allclose(low, high, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), True])
def test_invalid_coefficients(value) -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    for function in (local_mass_matrix, local_diffusion_matrix, local_convection_matrix):
        with pytest.raises(ValueError):
            function(b, value)


def test_negative_radii() -> None:
    b = TriangleBasis.from_vertices([[-1, 0], [0, 0], [0, 1]])
    for function in (
        local_mass_matrix,
        local_diffusion_matrix,
        local_convection_matrix,
        local_source_vector,
    ):
        with pytest.raises(ValueError, match="radii"):
            function(b, 1.0)


@pytest.mark.parametrize("value", [0.0, [1.0, 2.0], [[float("nan"), 0.0]] * 36])
def test_invalid_velocity(value) -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="Velocity"):
        local_convection_matrix(b, 1.0, lambda p: value)


@pytest.mark.parametrize("source", [float("inf"), lambda p, t: [1, 2], lambda p, t: float("nan")])
def test_invalid_source(source) -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="Source"):
        local_source_vector(b, source)


def test_invalid_time_and_order() -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="Time"):
        local_source_vector(b, time=float("nan"))
    with pytest.raises(ValueError, match="order"):
        local_source_vector(b, order=0)


def test_invalid_material() -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="Density"):
        element_matrices(b, MaterialConfig(1.0, -1.0, 1.0))
    with pytest.raises(ValueError, match="Specific heat"):
        element_matrices(b, MaterialConfig(1.0, 1.0, -1.0))
