"""Sparse global assembly of the axisymmetric Galerkin and SUPG systems."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.boundary import (
    BoundaryField,
    local_neumann_vector,
    local_robin_matrix,
    local_robin_vector,
)
from axisym_heat_fem.config import ProblemConfig
from axisym_heat_fem.elements import (
    SourceField,
    VelocityField,
    element_matrices,
    local_source_vector,
)
from axisym_heat_fem.mesh import Mesh, generate_mesh
from axisym_heat_fem.stabilization import SUPGElement, supg_matrices
from axisym_heat_fem.velocity import CirculationVelocity

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]


def _scatter_matrix(indices: IndexArray, values: FloatArray, size: int) -> csr_matrix:
    """Sum all local entries in COO and remove explicit zeros in CSR."""
    width = indices.shape[1]
    rows = np.repeat(indices, width, axis=1).ravel()
    cols = np.tile(indices, (1, width)).ravel()
    result = coo_matrix((values.ravel(), (rows, cols)), shape=(size, size)).tocsr()
    result.eliminate_zeros()
    result.sort_indices()
    return result


@dataclass(frozen=True, slots=True)
class LoadVectors:
    """Global load contributions with the common factor 2*pi omitted."""

    volume: FloatArray
    neumann: FloatArray
    robin: FloatArray
    supg: FloatArray

    @property
    def total(self) -> FloatArray:
        return self.volume + self.neumann + self.robin + self.supg


@dataclass(frozen=True, slots=True)
class _LoadAssembler:
    mesh: Mesh
    config: ProblemConfig
    bases: tuple[TriangleBasis, ...]
    corrections: tuple[SUPGElement, ...]
    source: SourceField
    bottom_flux: BoundaryField
    wall_ambient: BoundaryField
    top_ambient: BoundaryField

    @property
    def is_constant(self) -> bool:
        return not any(
            callable(field)
            for field in (self.source, self.bottom_flux, self.wall_ambient, self.top_ambient)
        )

    def evaluate(self, time: float) -> LoadVectors:
        mesh, config = self.mesh, self.config
        order = config.quadrature_order
        volume, neumann, robin, supg = np.zeros((4, mesh.node_count))
        for ids, basis, correction in zip(mesh.elements, self.bases, self.corrections, strict=True):
            np.add.at(volume, ids, local_source_vector(basis, self.source, time, order))
            np.add.at(supg, ids, correction.source_vector(self.source, time))
        for ids in mesh.bottom_edges:
            local = local_neumann_vector(mesh.nodes[ids], self.bottom_flux, time, order)
            np.add.at(neumann, ids, local)
        for edges, bc, ambient in (
            (mesh.wall_edges, config.boundary.wall, self.wall_ambient),
            (mesh.top_edges, config.boundary.top, self.top_ambient),
        ):
            for ids in edges:
                local = local_robin_vector(
                    mesh.nodes[ids], bc.heat_transfer_coefficient, ambient, time, order
                )
                np.add.at(robin, ids, local)
        for vector in (volume, neumann, robin, supg):
            vector.setflags(write=False)
        return LoadVectors(volume, neumann, robin, supg)


@dataclass(frozen=True, slots=True)
class GlobalSystem:
    """Time-independent CSR operators and loads evaluated at arbitrary times."""

    mesh: Mesh
    mass: csr_matrix
    diffusion: csr_matrix
    convection: csr_matrix
    robin: csr_matrix
    supg_mass: csr_matrix
    supg_convection: csr_matrix
    supg_diffusion: csr_matrix
    peclet: FloatArray
    tau: FloatArray
    time_step: float
    _loads: _LoadAssembler
    _constant_loads: LoadVectors | None

    @property
    def effective_mass(self) -> csr_matrix:
        return self.mass + self.supg_mass

    @property
    def spatial(self) -> csr_matrix:
        return (
            self.diffusion
            + self.convection
            + self.robin
            + self.supg_convection
            + self.supg_diffusion
        )

    @property
    def system_matrix(self) -> csr_matrix:
        """Backward Euler left-hand side for the configured fixed time step."""
        return self.effective_mass / self.time_step + self.spatial

    def load_components(self, time: float = 0.0) -> LoadVectors:
        if not math.isfinite(time):
            raise ValueError("Time must be finite")
        if self._constant_loads is not None:
            return self._constant_loads
        return self._loads.evaluate(time)

    def load_vector(self, time: float = 0.0) -> FloatArray:
        return self.load_components(time).total


def assemble_system(
    config: ProblemConfig,
    *,
    velocity: VelocityField | None = None,
    source: SourceField | None = None,
    bottom_flux: BoundaryField | None = None,
    wall_ambient: BoundaryField | None = None,
    top_ambient: BoundaryField | None = None,
) -> GlobalSystem:
    """Assemble operators once; allow manufactured source and boundary fields.

    None means use the corresponding configuration value. To turn off motion,
    set config.max_speed to zero. Velocity and material must be time-independent.
    The SUPG corrections use config.time.step, so changing dt requires reassembly.
    """
    if config.stabilization not in {"none", "supg"}:
        raise ValueError("Unknown stabilization method")
    mesh = generate_mesh(config.geometry, config.mesh)
    if velocity is None:
        velocity = CirculationVelocity.from_config(config)
    n, count = mesh.node_count, mesh.element_count
    values = np.empty((6, count, 3, 3), dtype=np.float64)
    pe = np.empty(count)
    tau = np.empty(count)
    bases = []
    corrections = []
    for i, ids in enumerate(mesh.elements):
        basis = TriangleBasis.from_vertices(mesh.nodes[ids])
        local = element_matrices(basis, config.material, velocity, config.quadrature_order)
        supg = supg_matrices(
            basis,
            config.material,
            velocity,
            config.time.step,
            config.quadrature_order,
            enabled=config.stabilization == "supg",
        )
        values[:, i] = (
            local.mass,
            local.diffusion,
            local.convection,
            supg.mass,
            supg.convection,
            supg.diffusion,
        )
        pe[i], tau[i] = supg.peclet, supg.tau
        bases.append(basis)
        corrections.append(supg)
    mass, diffusion, convection, sm, sc, sd = (
        _scatter_matrix(mesh.elements, data, n) for data in values
    )
    edges = np.concatenate((mesh.wall_edges, mesh.top_edges))
    groups = ((mesh.wall_edges, config.boundary.wall), (mesh.top_edges, config.boundary.top))
    boundary_values = np.stack(
        [
            local_robin_matrix(mesh.nodes[ids], bc.heat_transfer_coefficient)
            for group, bc in groups
            for ids in group
        ]
    )
    robin = _scatter_matrix(edges, boundary_values, n)
    for array in (pe, tau):
        array.setflags(write=False)
    loads = _LoadAssembler(
        mesh,
        config,
        tuple(bases),
        tuple(corrections),
        config.source_value if source is None else source,
        config.heating_flux if bottom_flux is None else bottom_flux,
        config.boundary.wall.ambient_temperature if wall_ambient is None else wall_ambient,
        config.boundary.top.ambient_temperature if top_ambient is None else top_ambient,
    )
    constant_loads = loads.evaluate(config.time.start) if loads.is_constant else None
    return GlobalSystem(
        mesh,
        mass,
        diffusion,
        convection,
        robin,
        sm,
        sc,
        sd,
        pe,
        tau,
        config.time.step,
        loads,
        constant_loads,
    )
