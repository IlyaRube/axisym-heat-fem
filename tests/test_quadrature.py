import math

import numpy as np
import pytest

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.config import GeometryConfig, MeshConfig
from axisym_heat_fem.mesh import generate_mesh
from axisym_heat_fem.quadrature import (
    edge_quadrature,
    interval_quadrature,
    reference_triangle_quadrature,
    triangle_quadrature,
)


@pytest.mark.parametrize("order", [1, 2, 3, 6])
def test_interval_polynomial_exactness(order: int) -> None:
    rule = interval_quadrature(order)
    assert rule.points.shape == (order,)
    assert np.all(rule.weights > 0)
    for degree in range(2 * order):
        assert rule.integrate(rule.points**degree) == pytest.approx(1.0 / (degree + 1), abs=1e-14)


@pytest.mark.parametrize("order", [1, 2, 3, 6])
def test_reference_triangle_polynomial_exactness(order: int) -> None:
    rule = reference_triangle_quadrature(order)
    p, q = rule.points.T
    assert rule.points.shape == (order**2, 2)
    assert np.all(p > 0) and np.all(q > 0) and np.all(p + q < 1)
    assert np.all(rule.weights > 0)
    for i in range(2 * order - 1):
        for j in range(2 * order - 1 - i):
            exact = math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
            assert rule.integrate(p**i * q**j) == pytest.approx(exact, abs=1e-14)


@pytest.fixture
def basis() -> TriangleBasis:
    return TriangleBasis.from_vertices([[0.1, 0.2], [0.4, 0.3], [0.2, 0.7]])


def test_physical_triangle_area(basis: TriangleBasis) -> None:
    rule = triangle_quadrature(basis)
    assert rule.weights.sum() == pytest.approx(basis.area)
    np.testing.assert_allclose(rule.integrate(rule.points), basis.area * basis.vertices.mean(0))


def test_radial_triangle_volume(basis: TriangleBasis) -> None:
    rule = triangle_quadrature(basis, radial_weight=True)
    assert rule.weights.sum() == pytest.approx(basis.area * basis.vertices[:, 0].mean())


def test_weighted_mass_matrix(basis: TriangleBasis) -> None:
    rule = triangle_quadrature(basis, radial_weight=True)
    shape = basis.evaluate(rule.points)
    actual = rule.integrate(shape[:, :, None] * shape[:, None, :])
    r1, r2, r3 = basis.vertices[:, 0]
    expected = (
        basis.area
        / 60
        * np.array(
            [
                [6 * r1 + 2 * r2 + 2 * r3, 2 * r1 + 2 * r2 + r3, 2 * r1 + r2 + 2 * r3],
                [2 * r1 + 2 * r2 + r3, 2 * r1 + 6 * r2 + 2 * r3, r1 + 2 * r2 + 2 * r3],
                [2 * r1 + r2 + 2 * r3, r1 + 2 * r2 + 2 * r3, 2 * r1 + 2 * r2 + 6 * r3],
            ]
        )
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)


def test_edge_length_and_linear_moments() -> None:
    vertices = np.array([[0.1, 0.2], [0.4, 0.6]])
    rule = edge_quadrature(vertices)
    assert rule.weights.sum() == pytest.approx(0.5)
    np.testing.assert_allclose(rule.integrate(rule.points), 0.5 * vertices.mean(0))
    reverse = edge_quadrature(vertices[::-1])
    np.testing.assert_allclose(reverse.integrate(reverse.points**2), rule.integrate(rule.points**2))


def test_weighted_boundary_matrix() -> None:
    rule = edge_quadrature([[0.1, 0.0], [0.4, 0.0]], radial_weight=True)
    s = (rule.points[:, 0] - 0.1) / 0.3
    shape = np.column_stack((1 - s, s))
    actual = rule.integrate(shape[:, :, None] * shape[:, None, :])
    expected = 0.3 / 12 * np.array([[0.7, 0.5], [0.5, 1.3]])
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_axis_has_zero_radial_measure() -> None:
    rule = edge_quadrature([[0.0, 0.0], [0.0, 0.15]], radial_weight=True)
    np.testing.assert_array_equal(rule.weights, 0)


def test_full_mesh_volume_and_surfaces() -> None:
    radius, height = 0.1, 0.15
    mesh = generate_mesh(GeometryConfig(radius, height), MeshConfig(20, 30))
    volume = sum(
        triangle_quadrature(
            TriangleBasis.from_vertices(mesh.nodes[indices]), radial_weight=True
        ).weights.sum()
        for indices in mesh.elements
    )
    assert 2 * math.pi * volume == pytest.approx(math.pi * radius**2 * height, rel=1e-13)
    for edges, exact in (
        (mesh.bottom_edges, math.pi * radius**2),
        (mesh.top_edges, math.pi * radius**2),
        (mesh.wall_edges, 2 * math.pi * radius * height),
        (mesh.axis_edges, 0.0),
    ):
        area = sum(edge_quadrature(mesh.nodes[e], radial_weight=True).weights.sum() for e in edges)
        assert 2 * math.pi * area == pytest.approx(exact, abs=1e-14)


def test_read_only_arrays(basis: TriangleBasis) -> None:
    for rule in (
        interval_quadrature(),
        reference_triangle_quadrature(),
        triangle_quadrature(basis),
    ):
        assert not rule.points.flags.writeable
        assert not rule.weights.flags.writeable


@pytest.mark.parametrize("order", [0, -1, 2.5, True])
def test_invalid_order(order: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        interval_quadrature(order)
    with pytest.raises(ValueError, match="positive integer"):
        reference_triangle_quadrature(order)


@pytest.mark.parametrize("vertices", [[[0, 0], [0, 0]], [[0, 0]], [[0, 0], [np.nan, 0]]])
def test_invalid_edge(vertices: list) -> None:
    with pytest.raises(ValueError):
        edge_quadrature(vertices)


def test_negative_radius() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        edge_quadrature([[-1, 0], [-1, 1]], radial_weight=True)
    basis = TriangleBasis.from_vertices([[-1, 0], [0, 0], [-1, 1]])
    with pytest.raises(ValueError, match="nonnegative"):
        triangle_quadrature(basis, radial_weight=True)


@pytest.mark.parametrize("values", [1.0, [1.0], [np.nan] * 6])
def test_invalid_samples(values: object) -> None:
    with pytest.raises(ValueError):
        interval_quadrature().integrate(values)
