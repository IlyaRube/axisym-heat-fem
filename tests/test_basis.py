import numpy as np
import pytest

from axisym_heat_fem.basis import TriangleBasis, reference_basis
from axisym_heat_fem.config import GeometryConfig, MeshConfig
from axisym_heat_fem.mesh import generate_mesh


@pytest.fixture
def triangle() -> TriangleBasis:
    return TriangleBasis.from_vertices([[0.2, 0.3], [2.2, 0.8], [0.7, 1.8]])


def test_reference_vertices() -> None:
    np.testing.assert_array_equal(reference_basis([[0, 0], [1, 0], [0, 1]]), np.eye(3))


def test_reference_centroid() -> None:
    np.testing.assert_allclose(reference_basis([1 / 3, 1 / 3]), np.full(3, 1 / 3))


def test_reference_batch_shape() -> None:
    result = reference_basis(np.zeros((2, 4, 2)))
    assert result.shape == (2, 4, 3)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0)


def test_area_and_jacobian(triangle: TriangleBasis) -> None:
    np.testing.assert_allclose(triangle.jacobian, [[2, 0.5], [0.5, 1.5]])
    assert triangle.determinant == pytest.approx(2.75)
    assert triangle.area == pytest.approx(1.375)
    np.testing.assert_allclose(triangle.jacobian @ triangle.inverse_jacobian, np.eye(2), atol=1e-14)


def test_physical_vertices(triangle: TriangleBasis) -> None:
    np.testing.assert_allclose(triangle.evaluate(triangle.vertices), np.eye(3), atol=1e-14)


def test_coordinate_mapping(triangle: TriangleBasis) -> None:
    points = np.array([[0, 0], [0.2, 0.3], [1, 0], [0, 1]])
    physical = triangle.to_physical(points)
    np.testing.assert_allclose(physical[0], triangle.vertices[0])
    np.testing.assert_allclose(physical[2:], triangle.vertices[1:])
    np.testing.assert_allclose(triangle.to_reference(physical), points, atol=1e-14)


def test_partition_of_unity(triangle: TriangleBasis) -> None:
    points = triangle.to_physical([[0.1, 0.2], [0.3, 0.4], [0.5, 0.5]])
    values = triangle.evaluate(points)
    np.testing.assert_allclose(values.sum(axis=1), 1.0)
    assert np.all(values >= -1e-14)


def test_gradient_formula(triangle: TriangleBasis) -> None:
    r, z = triangle.vertices.T
    b = np.roll(z, -1) - np.roll(z, -2)
    d = np.roll(r, -2) - np.roll(r, -1)
    expected = np.column_stack((b, d)) / (2 * triangle.area)
    np.testing.assert_allclose(triangle.gradients, expected, atol=1e-14)
    np.testing.assert_allclose(triangle.gradients.sum(axis=0), [0, 0], atol=1e-14)


def test_nonsymmetric_jacobian_gradients() -> None:
    triangle = TriangleBasis.from_vertices([[0.1, 0.2], [2.1, 0.7], [1.1, 3.2]])
    np.testing.assert_allclose(
        triangle.gradients @ triangle.jacobian, [[-1, -1], [1, 0], [0, 1]], atol=1e-14
    )


def test_constant_interpolation(triangle: TriangleBasis) -> None:
    point = triangle.vertices.mean(axis=0)
    assert triangle.interpolate([20, 20, 20], point) == pytest.approx(20)
    np.testing.assert_allclose(triangle.field_gradient([20, 20, 20]), [0, 0], atol=1e-13)


def test_linear_interpolation(triangle: TriangleBasis) -> None:
    def exact(points):
        return 20 + 2 * points[..., 0] - 3 * points[..., 1]

    values = exact(triangle.vertices)
    points = triangle.to_physical([[0.1, 0.2], [0.4, 0.5], [0.3, 0.3]])
    np.testing.assert_allclose(triangle.interpolate(values, points), exact(points), atol=1e-13)
    np.testing.assert_allclose(triangle.field_gradient(values), [2, -3], atol=1e-13)


def test_mesh_integration() -> None:
    mesh = generate_mesh(GeometryConfig(0.1, 0.15), MeshConfig(20, 30))
    for element in mesh.elements:
        triangle = TriangleBasis.from_vertices(mesh.nodes[element])
        assert triangle.area == pytest.approx(0.005**2 / 2)
        np.testing.assert_allclose(triangle.evaluate(triangle.vertices), np.eye(3), atol=1e-13)
        np.testing.assert_allclose(triangle.gradients.sum(axis=0), [0, 0], atol=1e-12)
        nodal_values = 20 + 2 * triangle.vertices[:, 0] - 3 * triangle.vertices[:, 1]
        np.testing.assert_allclose(triangle.field_gradient(nodal_values), [2, -3], atol=1e-11)


def test_shared_edge_continuity() -> None:
    mesh = generate_mesh(GeometryConfig(0.1, 0.15), MeshConfig(1, 1))
    values = np.array([20, 21, 23, 24])
    first, second = mesh.elements
    a = TriangleBasis.from_vertices(mesh.nodes[first])
    b = TriangleBasis.from_vertices(mesh.nodes[second])
    points = np.linspace(mesh.nodes[0], mesh.nodes[3], 11)
    np.testing.assert_allclose(
        a.interpolate(values[first], points), b.interpolate(values[second], points)
    )


def test_immutable_arrays(triangle: TriangleBasis) -> None:
    for array in (
        triangle.vertices,
        triangle.jacobian,
        triangle.inverse_jacobian,
        triangle.gradients,
    ):
        assert not array.flags.writeable
    vertices = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    basis = TriangleBasis.from_vertices(vertices)
    vertices[0] = 9
    np.testing.assert_array_equal(basis.vertices[0], [0, 0])


@pytest.mark.parametrize(
    "vertices",
    [
        [[0, 0], [1, 0]],
        [[0, 0], [1, 0], [2, 0]],
        [[0, 0], [0, 1], [1, 0]],
        [[0, 0], [0, 0], [0, 1]],
        [[0, 0], [1, np.nan], [0, 1]],
        [[0, 0], [1, 0], [0, np.inf]],
    ],
)
def test_invalid_vertices(vertices) -> None:
    with pytest.raises(ValueError):
        TriangleBasis.from_vertices(vertices)


@pytest.mark.parametrize("points", [1.0, [0.0], [0.0, 0.0, 0.0], [np.nan, 0.0]])
def test_invalid_points(triangle: TriangleBasis, points) -> None:
    with pytest.raises(ValueError):
        triangle.evaluate(points)


@pytest.mark.parametrize("values", [[1, 2], [1, 2, np.inf], [[1, 2, 3]]])
def test_invalid_nodal_values(triangle: TriangleBasis, values) -> None:
    with pytest.raises(ValueError):
        triangle.field_gradient(values)
