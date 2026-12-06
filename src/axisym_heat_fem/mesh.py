"""Structured P1 triangular mesh of an axisymmetric meridional section."""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from axisym_heat_fem.config import GeometryConfig, MeshConfig

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]
BoundaryName = Literal["bottom", "axis", "wall", "top"]


@dataclass(frozen=True, slots=True)
class Mesh:
    """Nodes (r, z), CCW triangles and oriented boundary edges (zero-based)."""

    nodes: FloatArray
    elements: IndexArray
    bottom_edges: IndexArray
    axis_edges: IndexArray
    wall_edges: IndexArray
    top_edges: IndexArray
    radius: float
    height: float
    radial_divisions: int
    vertical_divisions: int

    @property
    def node_count(self) -> int:
        return self.nodes.shape[0]

    @property
    def element_count(self) -> int:
        return self.elements.shape[0]

    @property
    def radial_step(self) -> float:
        return self.radius / self.radial_divisions

    @property
    def vertical_step(self) -> float:
        return self.height / self.vertical_divisions

    def boundary_edges(self, name: BoundaryName) -> IndexArray:
        """Return edges of a named boundary, with interior on the left."""
        match name:
            case "bottom":
                return self.bottom_edges
            case "axis":
                return self.axis_edges
            case "wall":
                return self.wall_edges
            case "top":
                return self.top_edges
            case _:
                raise ValueError(f"Unknown boundary: {name}")


def generate_mesh(geometry: GeometryConfig, config: MeshConfig) -> Mesh:
    """Split each rectangular cell along its lower-left to upper-right diagonal."""
    radius, height = geometry.radius, geometry.height
    nr, nz = config.radial_divisions, config.vertical_divisions
    for name, value in (("radius", radius), ("height", height)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (("radial_divisions", nr), ("vertical_divisions", nz)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    r = np.linspace(0.0, radius, nr + 1)
    z = np.linspace(0.0, height, nz + 1)
    if np.any(np.diff(r) <= 0) or np.any(np.diff(z) <= 0):
        raise ValueError("Grid coordinates are not strictly increasing")
    rr, zz = np.meshgrid(r, z, indexing="xy")
    nodes = np.column_stack((rr.ravel(), zz.ravel()))
    ids = np.arange((nr + 1) * (nz + 1), dtype=np.int64).reshape(nz + 1, nr + 1)

    ll = ids[:-1, :-1].ravel()
    lr = ids[:-1, 1:].ravel()
    ur = ids[1:, 1:].ravel()
    ul = ids[1:, :-1].ravel()
    elements = np.empty((2 * nr * nz, 3), dtype=np.int64)
    elements[0::2] = np.column_stack((ll, lr, ur))
    elements[1::2] = np.column_stack((ll, ur, ul))

    bottom = np.column_stack((ids[0, :-1], ids[0, 1:]))
    wall = np.column_stack((ids[:-1, -1], ids[1:, -1]))
    top = np.column_stack((ids[-1, 1:][::-1], ids[-1, :-1][::-1]))
    axis = np.column_stack((ids[1:, 0][::-1], ids[:-1, 0][::-1]))

    for array in (nodes, elements, bottom, axis, wall, top):
        array.setflags(write=False)

    return Mesh(
        nodes=nodes,
        elements=elements,
        bottom_edges=bottom,
        axis_edges=axis,
        wall_edges=wall,
        top_edges=top,
        radius=radius,
        height=height,
        radial_divisions=nr,
        vertical_divisions=nz,
    )
