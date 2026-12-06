"""Local Galerkin matrices and volume loads for axisymmetric P1 heat transfer."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.config import MaterialConfig
from axisym_heat_fem.quadrature import triangle_quadrature

FloatArray = NDArray[np.float64]
VelocityField = Callable[[FloatArray], ArrayLike]
SourceField = float | Callable[[FloatArray, float], ArrayLike]


def _positive(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _radii(basis: TriangleBasis) -> FloatArray:
    radii = basis.vertices[:, 0]
    if np.any(radii < 0):
        raise ValueError("Element radii must be nonnegative")
    return radii


def local_mass_matrix(basis: TriangleBasis, heat_capacity: float) -> FloatArray:
    """Consistent mass matrix for constant volumetric heat capacity rho*Cp."""
    c = _positive(heat_capacity, "Volumetric heat capacity")
    r1, r2, r3 = _radii(basis)
    s = r1 + r2 + r3
    return (c * basis.area / 60) * np.array(
        [
            [2 * s + 4 * r1, 2 * s - r3, 2 * s - r2],
            [2 * s - r3, 2 * s + 4 * r2, 2 * s - r1],
            [2 * s - r2, 2 * s - r1, 2 * s + 4 * r3],
        ]
    )


def local_diffusion_matrix(basis: TriangleBasis, conductivity: float) -> FloatArray:
    """Diffusion matrix with constant isotropic conductivity and radial weight."""
    lam = _positive(conductivity, "Thermal conductivity")
    radius = _radii(basis).mean()
    return (lam * basis.area * radius) * (basis.gradients @ basis.gradients.T)


def local_convection_matrix(
    basis: TriangleBasis,
    heat_capacity: float,
    velocity: VelocityField | None = None,
    order: int = 6,
) -> FloatArray:
    """Rows are test functions; columns are differentiated trial functions."""
    c = _positive(heat_capacity, "Volumetric heat capacity")
    _radii(basis)
    rule = triangle_quadrature(basis, order, radial_weight=True)
    if velocity is None:
        return np.zeros((3, 3))
    values = np.asarray(velocity(rule.points), dtype=np.float64)
    if values.shape != rule.points.shape or not np.all(np.isfinite(values)):
        raise ValueError("Velocity must return finite samples of shape (n_points, 2)")
    n = basis.evaluate(rule.points)
    beta = values @ basis.gradients.T
    return c * (n.T @ (rule.weights[:, None] * beta))


def local_source_vector(
    basis: TriangleBasis,
    source: SourceField = 0.0,
    time: float = 0.0,
    order: int = 6,
) -> FloatArray:
    """Volume source in W/m^3; callable signature is source(points, time)."""
    radii = _radii(basis)
    if not math.isfinite(time):
        raise ValueError("Time must be finite")
    if type(order) is not int or order < 1:
        raise ValueError("Quadrature order must be a positive integer")
    if not callable(source):
        value = float(source)
        if not math.isfinite(value):
            raise ValueError("Source must be finite")
        return (value * basis.area / 12) * (radii.sum() + radii)

    rule = triangle_quadrature(basis, order, radial_weight=True)
    values = np.asarray(source(rule.points, time), dtype=np.float64)
    if values.ndim == 0:
        values = np.full(rule.weights.shape, values)
    if values.shape != rule.weights.shape or not np.all(np.isfinite(values)):
        raise ValueError("Source must return a finite scalar or one value per point")
    return basis.evaluate(rule.points).T @ (rule.weights * values)


@dataclass(frozen=True, slots=True)
class ElementMatrices:
    """Time-independent volume matrices, excluding boundary and SUPG terms."""

    mass: FloatArray
    diffusion: FloatArray
    convection: FloatArray

    @property
    def spatial(self) -> FloatArray:
        return self.diffusion + self.convection


def element_matrices(
    basis: TriangleBasis,
    material: MaterialConfig,
    velocity: VelocityField | None = None,
    order: int = 6,
) -> ElementMatrices:
    """Assemble all three volume matrices; the common factor 2*pi is omitted."""
    rho = _positive(material.density, "Density")
    cp = _positive(material.specific_heat, "Specific heat")
    c = rho * cp
    return ElementMatrices(
        mass=local_mass_matrix(basis, c),
        diffusion=local_diffusion_matrix(basis, material.thermal_conductivity),
        convection=local_convection_matrix(basis, c, velocity, order),
    )
