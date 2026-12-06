import math
from collections import Counter

import numpy as np
import pytest

from axisym_heat_fem.config import GeometryConfig, MeshConfig
from axisym_heat_fem.mesh import Mesh, generate_mesh


@pytest.fixture
def mesh() -> Mesh:
    return generate_mesh(GeometryConfig(0.1, 0.15), MeshConfig(20, 30))


def test_minimal_mesh() -> None:
    mesh = generate_mesh(GeometryConfig(2.0, 3.0), MeshConfig(1, 1))
    np.testing.assert_array_equal(mesh.nodes, [[0, 0], [2, 0], [0, 3], [2, 3]])
    np.testing.assert_array_equal(mesh.elements, [[0, 1, 3], [0, 3, 2]])


def test_counts(mesh: Mesh) -> None:
    assert mesh.node_count == 651
    assert mesh.element_count == 1200
    assert mesh.nodes.shape == (651, 2)
    assert mesh.elements.shape == (1200, 3)
    assert mesh.radial_step == pytest.approx(0.005)
    assert mesh.vertical_step == pytest.approx(0.005)


def test_node_numbering(mesh: Mesh) -> None:
    for j in range(31):
        for i in range(21):
            np.testing.assert_allclose(mesh.nodes[j * 21 + i], [i * 0.005, j * 0.005])


def test_element_indices(mesh: Mesh) -> None:
    assert np.issubdtype(mesh.elements.dtype, np.integer)
    assert mesh.elements.min() == 0
    assert mesh.elements.max() == mesh.node_count - 1
    assert np.all(np.diff(np.sort(mesh.elements, axis=1), axis=1) > 0)
    assert np.unique(mesh.elements, axis=0).shape[0] == mesh.element_count
    assert np.unique(mesh.elements).size == mesh.node_count


def _signed_areas(mesh: Mesh) -> np.ndarray:
    vertices = mesh.nodes[mesh.elements]
    a = vertices[:, 1] - vertices[:, 0]
    b = vertices[:, 2] - vertices[:, 0]
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def test_orientation_and_element_areas(mesh: Mesh) -> None:
    areas = _signed_areas(mesh)
    assert np.all(areas > 0)
    np.testing.assert_allclose(areas, 0.005**2 / 2)
    assert areas.sum() == pytest.approx(0.1 * 0.15)


def test_axisymmetric_volume(mesh: Mesh) -> None:
    areas = _signed_areas(mesh)
    mean_r = mesh.nodes[mesh.elements, 0].mean(axis=1)
    assert 2 * math.pi * (areas @ mean_r) == pytest.approx(math.pi * 0.1**2 * 0.15)


@pytest.mark.parametrize(
    ("name", "coordinate", "value", "count", "length", "surface_area"),
    [
        ("bottom", 1, 0.0, 20, 0.1, math.pi * 0.1**2),
        ("axis", 0, 0.0, 30, 0.15, 0.0),
        ("wall", 0, 0.1, 30, 0.15, 2 * math.pi * 0.1 * 0.15),
        ("top", 1, 0.15, 20, 0.1, math.pi * 0.1**2),
    ],
)
def test_boundary_geometry(mesh, name, coordinate, value, count, length, surface_area):
    edges = mesh.boundary_edges(name)
    assert edges.shape == (count, 2)
    points = mesh.nodes[edges]
    np.testing.assert_allclose(points[:, :, coordinate], value)
    lengths = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    assert np.all(lengths > 0)
    assert lengths.sum() == pytest.approx(length)
    assert 2 * math.pi * (lengths @ points[:, :, 0].mean(axis=1)) == pytest.approx(surface_area)


def test_boundary_topology(mesh: Mesh) -> None:
    incidence = Counter()
    oriented = Counter()
    for a, b, c in mesh.elements:
        for u, v in ((a, b), (b, c), (c, a)):
            incidence[tuple(sorted((u, v)))] += 1
            oriented[(u, v)] += 1
    boundary = np.vstack((mesh.bottom_edges, mesh.wall_edges, mesh.top_edges, mesh.axis_edges))
    actual = [tuple(sorted(edge)) for edge in boundary]
    assert len(set(actual)) == len(actual)
    assert set(actual) == {edge for edge, count in incidence.items() if count == 1}
    assert all(count in (1, 2) for count in incidence.values())
    for u, v in boundary:
        assert oriented[(u, v)] == 1
        assert oriented[(v, u)] == 0
    for (u, v), count in incidence.items():
        if count == 2:
            assert oriented[(u, v)] == oriented[(v, u)] == 1


def test_boundary_normals(mesh: Mesh) -> None:
    for name, normal in (
        ("bottom", [0, -1]),
        ("wall", [1, 0]),
        ("top", [0, 1]),
        ("axis", [-1, 0]),
    ):
        points = mesh.nodes[mesh.boundary_edges(name)]
        tangent = points[:, 1] - points[:, 0]
        unit = tangent / np.linalg.norm(tangent, axis=1)[:, None]
        normals = np.column_stack((unit[:, 1], -unit[:, 0]))
        np.testing.assert_allclose(normals, np.broadcast_to(normal, normals.shape))


def test_read_only_arrays(mesh: Mesh) -> None:
    for array in (
        mesh.nodes,
        mesh.elements,
        mesh.bottom_edges,
        mesh.axis_edges,
        mesh.wall_edges,
        mesh.top_edges,
    ):
        assert not array.flags.writeable


def test_unknown_boundary(mesh: Mesh) -> None:
    with pytest.raises(ValueError, match="Unknown boundary"):
        mesh.boundary_edges("unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("geometry", "config"),
    [
        (GeometryConfig(0, 1), MeshConfig(1, 1)),
        (GeometryConfig(1, -1), MeshConfig(1, 1)),
        (GeometryConfig(math.nan, 1), MeshConfig(1, 1)),
        (GeometryConfig(1, math.inf), MeshConfig(1, 1)),
        (GeometryConfig(1, 1), MeshConfig(0, 1)),
        (GeometryConfig(1, 1), MeshConfig(1, -1)),
        (GeometryConfig(1, 1), MeshConfig(1.5, 1)),
        (GeometryConfig(1, 1), MeshConfig(1, True)),
    ],
)
def test_invalid_parameters(geometry: GeometryConfig, config: MeshConfig) -> None:
    with pytest.raises(ValueError):
        generate_mesh(geometry, config)
