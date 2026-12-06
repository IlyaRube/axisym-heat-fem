import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm

from axisym_heat_fem.assembly import GlobalSystem, assemble_system
from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.boundary import local_robin_matrix
from axisym_heat_fem.config import MeshConfig, ProblemConfig, load_config
from axisym_heat_fem.elements import element_matrices, local_source_vector
from axisym_heat_fem.stabilization import supg_matrices
from axisym_heat_fem.velocity import CirculationVelocity

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


@pytest.fixture(scope="module")
def physical_config() -> ProblemConfig:
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def physical(physical_config: ProblemConfig) -> GlobalSystem:
    return assemble_system(physical_config)


@pytest.fixture
def small(physical_config: ProblemConfig) -> ProblemConfig:
    return replace(physical_config, mesh=MeshConfig(3, 4))


def test_sparse_structure(physical: GlobalSystem) -> None:
    for matrix in (
        physical.mass,
        physical.diffusion,
        physical.convection,
        physical.robin,
        physical.supg_mass,
        physical.supg_convection,
        physical.supg_diffusion,
        physical.effective_mass,
        physical.spatial,
        physical.system_matrix,
    ):
        assert isinstance(matrix, csr_matrix)
        assert matrix.shape == (651, 651)
        assert matrix.has_canonical_format
        assert np.isfinite(matrix.data).all()
        assert matrix.nnz <= 4351
    assert physical.mass.nnz == 4351


def test_dense_reference(small: ProblemConfig) -> None:
    system = assemble_system(small)
    mesh = system.mesh
    n = mesh.node_count
    expected = np.zeros((7, n, n))
    velocity = CirculationVelocity.from_config(small)
    for ids in mesh.elements:
        b = TriangleBasis.from_vertices(mesh.nodes[ids])
        g = element_matrices(b, small.material, velocity, small.quadrature_order)
        s = supg_matrices(b, small.material, velocity, small.time.step, small.quadrature_order)
        for matrix, local in zip(
            expected[:6],
            (g.mass, g.diffusion, g.convection, s.mass, s.convection, s.diffusion),
            strict=True,
        ):
            matrix[np.ix_(ids, ids)] += local
    for edges, bc in ((mesh.wall_edges, small.boundary.wall), (mesh.top_edges, small.boundary.top)):
        for ids in edges:
            expected[6][np.ix_(ids, ids)] += local_robin_matrix(
                mesh.nodes[ids], bc.heat_transfer_coefficient
            )
    for actual, ref in zip(
        (
            system.mass,
            system.diffusion,
            system.convection,
            system.supg_mass,
            system.supg_convection,
            system.supg_diffusion,
            system.robin,
        ),
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(actual.toarray(), ref, atol=1e-14)


def test_mass_and_conservation(physical: GlobalSystem, physical_config: ProblemConfig) -> None:
    ones = np.ones(physical.mesh.node_count)
    assert 2 * math.pi * physical.mass.sum() == pytest.approx(
        physical_config.mass * physical_config.material.specific_heat
    )
    for matrix in (
        physical.diffusion,
        physical.convection,
        physical.supg_convection,
        physical.supg_diffusion,
    ):
        np.testing.assert_allclose(matrix @ ones, 0, atol=1e-12)
    for matrix in (
        physical.convection,
        physical.supg_mass,
        physical.supg_convection,
        physical.supg_diffusion,
    ):
        np.testing.assert_allclose(ones @ matrix, 0, atol=1e-12)
    for matrix in (physical.mass, physical.diffusion, physical.robin, physical.supg_convection):
        assert norm(matrix - matrix.T) <= 1e-12 * max(1.0, norm(matrix))
    assert norm(physical.convection + physical.convection.T) / norm(physical.convection) < 1e-12


def test_physical_loads(physical: GlobalSystem) -> None:
    loads = physical.load_components(0)
    assert 2 * math.pi * loads.neumann.sum() == pytest.approx(100.0)
    np.testing.assert_array_equal(loads.volume, 0)
    np.testing.assert_array_equal(loads.supg, 0)
    np.testing.assert_allclose(physical.robin @ np.full(651, 20.0), loads.robin, atol=1e-14)
    assert 2 * math.pi * (physical.robin @ np.full(651, 30) - loads.robin).sum() == (
        pytest.approx(4 * math.pi)
    )
    assert physical.load_components(600) is loads
    np.testing.assert_allclose(physical.load_vector(600), loads.total)


def test_constant_load_protection(physical: GlobalSystem) -> None:
    loads = physical.load_components()
    for vector in (loads.volume, loads.neumann, loads.robin, loads.supg):
        assert not vector.flags.writeable
    first = physical.load_vector()
    first[:] = 0
    assert np.linalg.norm(physical.load_vector()) > 0


def test_euler_operator(physical: GlobalSystem) -> None:
    expected = physical.effective_mass / physical.time_step + physical.spatial
    assert norm(physical.system_matrix - expected) == 0
    np.testing.assert_allclose(
        physical.effective_mass.toarray(), (physical.mass + physical.supg_mass).toarray()
    )


def test_diagnostics(physical: GlobalSystem) -> None:
    assert len(physical.peclet) == 1200
    assert np.count_nonzero(physical.peclet > 1) == 1183
    assert physical.peclet.max() == pytest.approx(245.41080155370054)
    assert physical.tau.min() == pytest.approx(0.2891218431699058)
    assert not physical.peclet.flags.writeable
    assert not physical.tau.flags.writeable


def test_disabled_supg(small: ProblemConfig) -> None:
    a = assemble_system(small)
    b = assemble_system(replace(small, stabilization="none"), source=10.0)
    np.testing.assert_array_equal(a.peclet, b.peclet)
    np.testing.assert_array_equal(b.tau, 0)
    for matrix in (b.supg_mass, b.supg_convection, b.supg_diffusion):
        assert matrix.nnz == 0
    np.testing.assert_array_equal(b.load_components().supg, 0)
    assert norm(a.mass - b.mass) == 0
    assert norm(a.convection - b.convection) == 0


def test_zero_velocity(small: ProblemConfig) -> None:
    a = assemble_system(replace(small, max_speed=0))
    for matrix in (a.convection, a.supg_mass, a.supg_convection, a.supg_diffusion):
        assert matrix.nnz == 0
    np.testing.assert_array_equal(a.peclet, 0)


def test_time_dependent_loads(small: ProblemConfig) -> None:
    a = assemble_system(
        small,
        source=lambda p, t: 2 * t + p[:, 0],
        bottom_flux=lambda p, t: 3 * t,
        wall_ambient=lambda p, t: 10 + t,
        top_ambient=lambda p, t: 10 + t,
    )
    t = 2.0
    loads = a.load_components(t)
    r, h = small.geometry.radius, small.geometry.height
    assert loads.volume.sum() == pytest.approx(2 * t * h * r**2 / 2 + h * r**3 / 3)
    assert loads.neumann.sum() == pytest.approx(3 * t * r**2 / 2)
    np.testing.assert_allclose(loads.robin, a.robin @ np.full(a.mesh.node_count, 10 + t))
    assert loads.supg.sum() == pytest.approx(0, abs=1e-14)
    assert np.linalg.norm(loads.supg) > 0
    assert not np.allclose(loads.total, a.load_vector(t + 1))
    expected = np.zeros(a.mesh.node_count)
    for ids in a.mesh.elements:
        b = TriangleBasis.from_vertices(a.mesh.nodes[ids])
        expected[ids] += local_source_vector(b, lambda p, t: 2 * t + p[:, 0], t)
    np.testing.assert_allclose(loads.volume, expected)


def test_custom_velocity_and_boundary(small: ProblemConfig) -> None:
    a = assemble_system(
        small,
        velocity=lambda p: np.zeros_like(p),
        bottom_flux=-2,
        wall_ambient=0,
        top_ambient=0,
        source=5,
    )
    assert a.convection.nnz == 0
    assert a.load_components().neumann.sum() == pytest.approx(-(small.geometry.radius**2))
    assert a.load_components().volume.sum() == pytest.approx(
        5 * small.geometry.volume / (2 * math.pi)
    )
    np.testing.assert_array_equal(a.load_components().robin, 0)


def test_equilibrium(small: ProblemConfig) -> None:
    a = assemble_system(small, bottom_flux=0)
    u = np.full(a.mesh.node_count, 20.0)
    np.testing.assert_allclose(a.spatial @ u, a.load_vector(), atol=1e-12)


@pytest.mark.parametrize("time", [math.nan, math.inf])
def test_invalid_time(physical: GlobalSystem, time: float) -> None:
    with pytest.raises(ValueError, match="Time"):
        physical.load_vector(time)


def test_invalid_stabilization(small: ProblemConfig) -> None:
    with pytest.raises(ValueError, match="stabilization"):
        assemble_system(replace(small, stabilization="invalid"))
