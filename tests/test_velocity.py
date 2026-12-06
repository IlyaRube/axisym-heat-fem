import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.config import GeometryConfig, MeshConfig, load_config
from axisym_heat_fem.mesh import generate_mesh
from axisym_heat_fem.quadrature import interval_quadrature, triangle_quadrature
from axisym_heat_fem.velocity import CirculationVelocity


@pytest.fixture
def velocity() -> CirculationVelocity:
    return CirculationVelocity(GeometryConfig(0.1, 0.15), 0.01)


def test_axis_midpoint(velocity: CirculationVelocity) -> None:
    assert velocity.amplitude == pytest.approx(0.005)
    np.testing.assert_allclose(velocity([0, 0.075]), [0, -0.01], atol=1e-15)


@pytest.mark.parametrize("speed", [0.0, 1e-5, 0.01, 1.0])
def test_normalization(speed: float) -> None:
    v = CirculationVelocity(GeometryConfig(0.1, 0.15), speed)
    r, z = np.meshgrid(np.linspace(0, 0.1, 201), np.linspace(0, 0.15, 201))
    values = v(np.stack((r, z), axis=-1))
    assert values.shape == (201, 201, 2)
    assert np.linalg.norm(values, axis=-1).max() == pytest.approx(speed, abs=1e-15)


@pytest.mark.parametrize("ratio", [1.2, 3.0, 10.0, 100.0])
def test_wide_cylinder_normalization(ratio: float) -> None:
    v = CirculationVelocity(GeometryConfig(ratio, 1.0), 0.4)
    # Independent optimization: optimize the vertical coordinate for each radius,
    # then optimize radius on a partition of the section to avoid local extrema.

    def radial_max(r: float) -> float:
        def objective(z: float) -> float:
            return -float(np.linalg.norm(v([r, z])))

        optimum = minimize_scalar(objective, bounds=(0, 0.5), method="bounded")
        return max(-optimum.fun, -objective(0.5))

    maxima = [radial_max(0.0)]
    edges = np.linspace(0, ratio, 11)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        opt = minimize_scalar(lambda r: -radial_max(r), bounds=(a, b), method="bounded")
        maxima.extend([-opt.fun, radial_max(b)])
    assert max(maxima) == pytest.approx(0.4, rel=2e-8)


@pytest.mark.parametrize("boundary", ["bottom", "top", "wall", "axis"])
def test_boundaries(velocity: CirculationVelocity, boundary: str) -> None:
    r = np.linspace(0, 0.1, 31)
    z = np.linspace(0, 0.15, 31)
    if boundary == "bottom":
        points = np.column_stack((r, np.zeros_like(r)))
    elif boundary == "top":
        points = np.column_stack((r, np.full_like(r, 0.15)))
    elif boundary == "wall":
        points = np.column_stack((np.full_like(z, 0.1), z))
    else:
        points = np.column_stack((np.zeros_like(z), z))
    values = velocity(points)
    np.testing.assert_array_equal(values[:, 0] if boundary == "axis" else values, 0.0)
    np.testing.assert_array_equal(velocity.streamfunction(points), 0.0)


def test_streamfunction_derivatives(velocity: CirculationVelocity) -> None:
    points = np.array([[0.02, 0.035], [0.04, 0.08], [0.08, 0.12]])
    eps = 1e-7
    dr, dz = np.array([eps, 0]), np.array([0, eps])
    dpsi_dr = velocity.streamfunction(points + dr) - velocity.streamfunction(points - dr)
    dpsi_dz = velocity.streamfunction(points + dz) - velocity.streamfunction(points - dz)
    expected = np.column_stack((-dpsi_dz, dpsi_dr)) / (2 * eps * points[:, :1])
    np.testing.assert_allclose(velocity(points), expected, rtol=1e-7, atol=1e-11)


def test_axisymmetric_divergence(velocity: CirculationVelocity) -> None:
    r, z = np.meshgrid(np.linspace(0.005, 0.095, 21), np.linspace(0.005, 0.145, 21))
    points = np.stack((r, z), axis=-1)
    eps = 1e-7
    dr, dz = np.array([eps, 0]), np.array([0, eps])
    radial = (r + eps) * velocity(points + dr)[..., 0] - (r - eps) * velocity(points - dr)[..., 0]
    axial = velocity(points + dz)[..., 1] - velocity(points - dz)[..., 1]
    divergence = radial / (2 * eps * r) + axial / (2 * eps)
    np.testing.assert_allclose(divergence, 0.0, atol=2e-9)


def test_zero_net_vertical_flux(velocity: CirculationVelocity) -> None:
    rule = interval_quadrature(8)
    r = 0.1 * rule.points
    for z in [0.02, 0.075, 0.12]:
        points = np.column_stack((r, np.full_like(r, z)))
        flux = 2 * math.pi * 0.1 * rule.integrate(r * velocity(points)[:, 1])
        assert abs(flux) < 1e-17


def test_mesh_quadrature_compatibility(velocity: CirculationVelocity) -> None:
    mesh = generate_mesh(velocity.geometry, MeshConfig(20, 30))
    for element in mesh.elements:
        basis = TriangleBasis.from_vertices(mesh.nodes[element])
        rule = triangle_quadrature(basis, 6, radial_weight=True)
        values = velocity(rule.points)
        assert values.shape == (36, 2)
        assert np.isfinite(values).all()
        assert np.linalg.norm(values, axis=1).max() <= velocity.max_speed * (1 + 1e-12)


def test_from_config() -> None:
    config = load_config("configs/physical.toml")
    velocity = CirculationVelocity.from_config(config)
    assert velocity.geometry == config.geometry
    assert velocity.max_speed == config.max_speed


@pytest.mark.parametrize("points", [1.0, [0.1], [float("nan"), 0.1], [-0.001, 0.0], [0.1, 0.151]])
def test_invalid_points(velocity: CirculationVelocity, points: object) -> None:
    with pytest.raises(ValueError):
        velocity(points)


@pytest.mark.parametrize("speed", [-1.0, float("nan"), float("inf"), True])
def test_invalid_speed(speed: float) -> None:
    with pytest.raises(ValueError):
        CirculationVelocity(GeometryConfig(0.1, 0.15), speed)


@pytest.mark.parametrize(
    "geometry",
    [GeometryConfig(0, 1), GeometryConfig(1, -1), GeometryConfig(float("inf"), 1)],
)
def test_invalid_geometry(geometry: GeometryConfig) -> None:
    with pytest.raises(ValueError):
        CirculationVelocity(geometry, 1.0)


def test_unsupported_aspect_ratio() -> None:
    with pytest.raises(ValueError, match="aspect ratio"):
        CirculationVelocity(GeometryConfig(1e200, 1.0), 1.0)


def test_boundary_roundoff(velocity: CirculationVelocity) -> None:
    points = [[-1e-17, 0.075], [0.1, 0.15 + 1e-16]]
    np.testing.assert_allclose(velocity(points), [[0.0, -0.01], [0.0, 0.0]], atol=1e-15)
