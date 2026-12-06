import math

import numpy as np
import pytest

from axisym_heat_fem.boundary import (
    local_neumann_vector,
    local_robin_matrix,
    local_robin_vector,
)
from axisym_heat_fem.config import GeometryConfig, MeshConfig
from axisym_heat_fem.mesh import generate_mesh
from axisym_heat_fem.quadrature import edge_quadrature, interval_quadrature

EDGES = [
    [[0.0, 0.0], [0.005, 0.0]],
    [[0.1, 0.0], [0.1, 0.005]],
    [[0.005, 0.15], [0.0, 0.15]],
    [[0.02, 0.03], [0.04, 0.09]],
]


@pytest.mark.parametrize("vertices", EDGES)
def test_robin_matrix_against_quadrature(vertices):
    rule = edge_quadrature(vertices, radial_weight=True)
    s = interval_quadrature().points
    n = np.column_stack((1 - s, s))
    matrix = local_robin_matrix(vertices, 10.0)
    expected = 10 * (n.T @ (rule.weights[:, None] * n))
    np.testing.assert_allclose(matrix, expected, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(matrix, matrix.T)
    assert np.linalg.eigvalsh(matrix).min() > 0


@pytest.mark.parametrize("vertices", EDGES)
def test_neumann_vector_against_quadrature(vertices):
    rule = edge_quadrature(vertices, radial_weight=True)
    s = interval_quadrature().points
    n = np.column_stack((1 - s, s))
    for value in (0.0, 5.0, -3.0):
        actual = local_neumann_vector(vertices, value)
        expected = n.T @ (rule.weights * value)
        np.testing.assert_allclose(actual, expected, atol=1e-15)
        np.testing.assert_allclose(
            actual, local_neumann_vector(vertices, lambda p, t, value=value: value)
        )


@pytest.mark.parametrize("vertices", EDGES)
def test_robin_constant_equilibrium(vertices):
    matrix = local_robin_matrix(vertices, 10.0)
    rhs = local_robin_vector(vertices, 10.0, 20.0)
    np.testing.assert_allclose(matrix @ np.full(2, 20.0), rhs, atol=1e-15)


def test_variable_flux_and_ambient():
    vertices = [[0.0, 0.0], [2.0, 0.0]]

    def field(points, time):
        return points[:, 0] + time

    # Integral of (r+3)*r*N_i on [0,2].
    expected = np.array([8 / 3, 6.0])
    np.testing.assert_allclose(local_neumann_vector(vertices, field, 3.0), expected)
    np.testing.assert_allclose(local_robin_vector(vertices, 2.0, field, 3.0), 2 * expected)


def test_axis_zero_measure():
    vertices = [[0.0, 0.0], [0.0, 0.15]]
    np.testing.assert_array_equal(local_robin_matrix(vertices, 10.0), np.zeros((2, 2)))
    np.testing.assert_array_equal(local_neumann_vector(vertices, 100.0), np.zeros(2))
    np.testing.assert_array_equal(local_robin_vector(vertices, 10.0, 20.0), np.zeros(2))


def test_zero_heat_transfer():
    np.testing.assert_array_equal(local_robin_matrix(EDGES[0], 0.0), np.zeros((2, 2)))
    np.testing.assert_array_equal(local_robin_vector(EDGES[0], 0.0, 20.0), np.zeros(2))


def test_reversed_edge():
    vertices = EDGES[0]
    matrix = local_robin_matrix(vertices, 10.0)
    rhs = local_neumann_vector(vertices, 5.0)
    np.testing.assert_allclose(local_robin_matrix(vertices[::-1], 10.0), matrix[::-1, ::-1])
    np.testing.assert_allclose(local_neumann_vector(vertices[::-1], 5.0), rhs[::-1])


def test_physical_power_and_heat_loss():
    radius, height, power, alpha = 0.1, 0.15, 100.0, 10.0
    mesh = generate_mesh(GeometryConfig(radius, height), MeshConfig(20, 30))
    flux = power / (math.pi * radius**2)
    supplied = (
        2
        * math.pi
        * sum(local_neumann_vector(mesh.nodes[e], flux).sum() for e in mesh.bottom_edges)
    )
    assert supplied == pytest.approx(power, rel=1e-14)
    edges = np.concatenate((mesh.wall_edges, mesh.top_edges))
    loss = (
        2
        * math.pi
        * sum(
            (
                local_robin_matrix(mesh.nodes[e], alpha) @ np.full(2, 30.0)
                - local_robin_vector(mesh.nodes[e], alpha, 20.0)
            ).sum()
            for e in edges
        )
    )
    assert loss == pytest.approx(alpha * 10 * (2 * math.pi * radius * height + math.pi * radius**2))


@pytest.mark.parametrize("alpha", [-1.0, np.inf, np.nan, True])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        local_robin_matrix(EDGES[0], alpha)
    with pytest.raises(ValueError):
        local_robin_vector(EDGES[0], alpha, 20.0)


@pytest.mark.parametrize(
    "vertices",
    [
        [[0, 0]],
        [[0, 0], [0, 0]],
        [[-1, 0], [0, 0]],
        [[0, 0], [np.nan, 0]],
    ],
)
def test_invalid_edge(vertices):
    with pytest.raises(ValueError):
        local_neumann_vector(vertices, 1.0)
    with pytest.raises(ValueError):
        local_robin_matrix(vertices, 1.0)


@pytest.mark.parametrize("flux", [np.inf, lambda p, t: np.ones((len(p), 2)), lambda p, t: np.nan])
def test_invalid_field(flux):
    with pytest.raises(ValueError):
        local_neumann_vector(EDGES[0], flux)


def test_invalid_time_and_order():
    with pytest.raises(ValueError):
        local_neumann_vector(EDGES[0], 1.0, time=np.nan)
    with pytest.raises(ValueError):
        local_neumann_vector(EDGES[0], 1.0, order=0)
