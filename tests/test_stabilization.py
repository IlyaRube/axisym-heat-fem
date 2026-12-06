import math
from pathlib import Path

import numpy as np
import pytest

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.config import MaterialConfig, load_config
from axisym_heat_fem.mesh import generate_mesh
from axisym_heat_fem.quadrature import triangle_quadrature
from axisym_heat_fem.stabilization import (
    element_size,
    peclet_number,
    stabilization_parameter,
    supg_matrices,
)
from axisym_heat_fem.velocity import CirculationVelocity

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"
MATERIAL = MaterialConfig(0.6, 998.2, 4182.0)


@pytest.fixture(
    params=[[[0, 0], [0.005, 0], [0.005, 0.005]], [[0.02, 0.01], [0.03, 0.012], [0.025, 0.025]]]
)
def basis(request: pytest.FixtureRequest) -> TriangleBasis:
    return TriangleBasis.from_vertices(request.param)


def constant_velocity(points: np.ndarray) -> np.ndarray:
    return np.broadcast_to([0.01, -0.02], points.shape)


def test_size() -> None:
    b = TriangleBasis.from_vertices([[0, 0], [3, 0], [0, 4]])
    assert element_size(b) == pytest.approx(5.0)


def test_peclet_and_tau() -> None:
    assert peclet_number(2.0, 0.5, 0.25) == pytest.approx(2.0)
    expected = 1 / math.sqrt((2 / 0.1) ** 2 + (2 * 2 / 0.5) ** 2 + (4 * 0.25 / 0.5**2) ** 2)
    assert stabilization_parameter(2.0, 0.5, 0.25, 0.1) == pytest.approx(expected)


def test_constant_velocity_exact_matrices(basis: TriangleBasis) -> None:
    result = supg_matrices(basis, MATERIAL, constant_velocity, 1.0)
    r = basis.vertices[:, 0]
    beta = basis.gradients @ np.array([0.01, -0.02])
    weighted_area = basis.area * r.mean()
    weighted_shapes = basis.area / 12 * (r.sum() + r)
    c = MATERIAL.volumetric_heat_capacity
    tau = result.tau
    np.testing.assert_allclose(result.mass, tau * c * np.outer(beta, weighted_shapes))
    np.testing.assert_allclose(result.convection, tau * c * weighted_area * np.outer(beta, beta))
    expected_d = (
        -tau * MATERIAL.thermal_conductivity * basis.area * np.outer(beta, basis.gradients[:, 0])
    )
    np.testing.assert_allclose(result.diffusion, expected_d)
    assert np.linalg.norm(result.diffusion) > 0.0
    np.testing.assert_allclose(result.spatial, result.convection + result.diffusion)
    np.testing.assert_allclose(result.source_vector(100), tau * 100 * weighted_area * beta)


def test_matrix_properties(basis: TriangleBasis) -> None:
    s = supg_matrices(basis, MATERIAL, constant_velocity, 1.0)
    np.testing.assert_allclose(s.convection, s.convection.T, atol=1e-14)
    assert np.linalg.eigvalsh(s.convection).min() >= -1e-12
    for matrix in (s.mass, s.convection, s.diffusion):
        np.testing.assert_allclose(matrix.sum(axis=0), 0.0, atol=1e-12)
    for matrix in (s.convection, s.diffusion):
        np.testing.assert_allclose(matrix.sum(axis=1), 0.0, atol=1e-12)
    assert not np.allclose(s.mass.sum(axis=1), 0.0)
    assert s.source_vector(20).sum() == pytest.approx(0.0, abs=1e-12)


def test_zero_velocity_and_disabled(basis: TriangleBasis) -> None:
    enabled = supg_matrices(basis, MATERIAL, constant_velocity, 1.0)
    disabled = supg_matrices(basis, MATERIAL, constant_velocity, 1.0, enabled=False)
    assert disabled.peclet == enabled.peclet
    assert disabled.tau == 0.0
    stationary = supg_matrices(basis, MATERIAL, None, 1.0)
    assert stationary.peclet == 0.0
    assert stationary.tau > 0.0
    for result in (stationary, disabled):
        for array in (result.mass, result.convection, result.diffusion, result.source_vector(4)):
            np.testing.assert_array_equal(array, 0.0)


def test_variable_velocity_quadrature(basis: TriangleBasis) -> None:
    def velocity(points: np.ndarray) -> np.ndarray:
        return np.column_stack((points[:, 1], -points[:, 0]))

    result = supg_matrices(basis, MATERIAL, velocity, 0.2)
    q = triangle_quadrature(basis, 12)
    n = basis.evaluate(q.points)
    beta = velocity(q.points) @ basis.gradients.T
    c = MATERIAL.volumetric_heat_capacity
    lam = MATERIAL.thermal_conductivity
    radial = q.points[:, 0]
    mass = q.integrate(radial[:, None, None] * beta[:, :, None] * n[:, None, :])
    convection = q.integrate(radial[:, None, None] * beta[:, :, None] * beta[:, None, :])
    diffusion = q.integrate(beta[:, :, None] * basis.gradients[None, None, :, 0])
    np.testing.assert_allclose(result.mass, result.tau * c * mass, atol=1e-12)
    np.testing.assert_allclose(result.convection, result.tau * c * convection, atol=1e-12)
    np.testing.assert_allclose(result.diffusion, -result.tau * lam * diffusion, atol=1e-12)


def test_manufactured_residual() -> None:
    # u(r,z,t) = 20 + 2*r - 3*z + 0.4*t; test away from the axis.
    b = TriangleBasis.from_vertices([[0.02, 0.01], [0.03, 0.01], [0.03, 0.02]])
    s = supg_matrices(b, MATERIAL, constant_velocity, 0.25)
    c = MATERIAL.volumetric_heat_capacity
    lam = MATERIAL.thermal_conductivity

    def source(points: np.ndarray, time: float) -> np.ndarray:
        return (
            c * (0.4 + constant_velocity(points) @ np.array([2.0, -3.0])) - 2 * lam / points[:, 0]
        )

    nodal = 20 + b.vertices @ np.array([2.0, -3.0]) + 0.4 * 0.25
    derivative = np.full(3, 0.4)
    np.testing.assert_allclose(
        s.mass @ derivative + s.spatial @ nodal,
        s.source_vector(source, 0.25),
        atol=1e-12,
        rtol=1e-10,
    )


def test_time_dependent_source(basis: TriangleBasis) -> None:
    s = supg_matrices(basis, MATERIAL, constant_velocity, 1.0)
    q = triangle_quadrature(basis, 12, radial_weight=True)
    beta = constant_velocity(q.points) @ basis.gradients.T
    expected = s.tau * q.integrate(beta * (2 * q.points[:, 0] + 3.0)[:, None])
    np.testing.assert_allclose(s.source_vector(lambda p, t: 2 * p[:, 0] + t, 3.0), expected)
    np.testing.assert_allclose(s.source_vector(lambda p, t: t, 3.0), s.source_vector(3.0))


def test_centroid_stagnation() -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    center = b.vertices.mean(axis=0)
    s = supg_matrices(b, MATERIAL, lambda p: p - center, 1.0)
    assert s.centroid_speed == 0.0
    assert s.peclet == 0.0
    assert np.linalg.norm(s.convection) > 0.0


def test_physical_mesh() -> None:
    config = load_config(CONFIG_PATH)
    mesh = generate_mesh(config.geometry, config.mesh)
    v = CirculationVelocity.from_config(config)
    peclet = []
    for e in mesh.elements:
        b = TriangleBasis.from_vertices(mesh.nodes[e])
        s = supg_matrices(b, config.material, v, config.time.step, config.quadrature_order)
        peclet.append(s.peclet)
        assert 0.0 < s.tau <= config.time.step / 2
        for matrix in (s.mass, s.convection, s.diffusion):
            assert np.all(np.isfinite(matrix))
            np.testing.assert_allclose(matrix.sum(axis=0), 0.0, atol=1e-12)
        np.testing.assert_array_equal(s.source_vector(), 0.0)
    bound = peclet_number(config.max_speed, s.size, config.material.thermal_diffusivity)
    assert 1.0 < max(peclet) <= bound * (1 + 1e-12)


def test_read_only(basis: TriangleBasis) -> None:
    s = supg_matrices(basis, MATERIAL, constant_velocity, 1.0)
    for array in (s.mass, s.convection, s.diffusion, s.points, s.weighted_test):
        assert not array.flags.writeable


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, True])
def test_invalid_speed(value: float) -> None:
    with pytest.raises(ValueError):
        peclet_number(value, 1.0, 1.0)
    with pytest.raises(ValueError):
        stabilization_parameter(value, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, True])
def test_invalid_positive_parameters(value: float) -> None:
    with pytest.raises(ValueError):
        peclet_number(1.0, value, 1.0)
    with pytest.raises(ValueError):
        peclet_number(1.0, 1.0, value)
    with pytest.raises(ValueError):
        stabilization_parameter(1.0, 1.0, 1.0, value)


@pytest.mark.parametrize(
    "material", [MaterialConfig(0, 1, 1), MaterialConfig(1, -1, 1), MaterialConfig(1, 1, math.nan)]
)
def test_invalid_material(material: MaterialConfig) -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError):
        supg_matrices(b, material, None, 1.0)


@pytest.mark.parametrize("velocity", [lambda p: 0.0, lambda p: np.full_like(p, np.nan)])
def test_invalid_velocity(velocity) -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="Velocity"):
        supg_matrices(b, MATERIAL, velocity, 1.0)


@pytest.mark.parametrize(
    "source", [math.inf, lambda p, t: [1, 2], lambda p, t: np.full(len(p), np.nan)]
)
def test_invalid_source(source) -> None:
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    s = supg_matrices(b, MATERIAL, constant_velocity, 1.0)
    with pytest.raises(ValueError, match="Source"):
        s.source_vector(source)


def test_invalid_geometry_and_options() -> None:
    b = TriangleBasis.from_vertices([[-1, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="radii"):
        supg_matrices(b, MATERIAL, None, 1.0)
    b = TriangleBasis.from_vertices([[0, 0], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="boolean"):
        supg_matrices(b, MATERIAL, None, 1.0, enabled=1)
    with pytest.raises(ValueError, match="order"):
        supg_matrices(b, MATERIAL, None, 1.0, order=0)
    s = supg_matrices(b, MATERIAL, None, 1.0)
    with pytest.raises(ValueError, match="Time"):
        s.source_vector(0.0, math.nan)
