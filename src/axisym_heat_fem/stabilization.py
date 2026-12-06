"""Residual-based SUPG for transient axisymmetric P1 heat transfer."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.config import MaterialConfig
from axisym_heat_fem.elements import SourceField, VelocityField
from axisym_heat_fem.quadrature import triangle_quadrature

FloatArray = NDArray[np.float64]


def _positive(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _nonnegative(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def element_size(basis: TriangleBasis) -> float:
    """Longest edge of a physical triangle, in metres."""
    edges = basis.vertices - np.roll(basis.vertices, 1, axis=0)
    return _positive(float(np.linalg.norm(edges, axis=1).max()), "Element size")


def peclet_number(speed: float, size: float, diffusivity: float) -> float:
    """Element Peclet number, using the supplied representative speed."""
    v = _nonnegative(speed, "Speed")
    h = _positive(size, "Element size")
    a = _positive(diffusivity, "Thermal diffusivity")
    return v * h / (2.0 * a)


def stabilization_parameter(
    speed: float, size: float, diffusivity: float, time_step: float
) -> float:
    """Transient SUPG time scale in seconds, based on the centroid speed."""
    v = _nonnegative(speed, "Speed")
    h = _positive(size, "Element size")
    a = _positive(diffusivity, "Thermal diffusivity")
    dt = _positive(time_step, "Time step")
    return 1.0 / math.hypot(2.0 / dt, 2.0 * v / h, 4.0 * a / h**2)


def _velocity_samples(velocity: VelocityField | None, points: FloatArray) -> FloatArray:
    if velocity is None:
        return np.zeros_like(points)
    values = np.asarray(velocity(points), dtype=np.float64)
    if values.shape != points.shape or not np.all(np.isfinite(values)):
        raise ValueError("Velocity must return finite samples of shape (n_points, 2)")
    return values


@dataclass(frozen=True, slots=True)
class SUPGElement:
    """Local corrections and cached test weights for time-dependent volume loads."""

    mass: FloatArray
    convection: FloatArray
    diffusion: FloatArray
    tau: float
    peclet: float
    size: float
    centroid_speed: float
    points: FloatArray
    weighted_test: FloatArray

    @property
    def spatial(self) -> FloatArray:
        return self.convection + self.diffusion

    def source_vector(self, source: SourceField = 0.0, time: float = 0.0) -> FloatArray:
        """Integrate tau*(v.grad N_i)*f*r; callable is source(points, time)."""
        if not math.isfinite(time):
            raise ValueError("Time must be finite")
        samples: ArrayLike = source(self.points, time) if callable(source) else source
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(self.points.shape[0], values)
        if values.shape != (self.points.shape[0],) or not np.all(np.isfinite(values)):
            raise ValueError("Source must return a finite scalar or one value per point")
        return self.weighted_test.T @ values


def supg_matrices(
    basis: TriangleBasis,
    material: MaterialConfig,
    velocity: VelocityField | None,
    time_step: float,
    order: int = 6,
    *,
    enabled: bool = True,
) -> SUPGElement:
    """Integrate residual corrections for constant material and stationary velocity.

    For P1, the cylindrical Laplacian is dN/dr / r, not zero. Its radial
    weight cancels analytically, so diffusion uses unweighted quadrature.
    Rows correspond to test functions, columns to trial functions. Omit 2*pi.
    Disabled stabilization preserves Peclet diagnostics but sets tau to zero.
    """
    rho = _positive(material.density, "Density")
    cp = _positive(material.specific_heat, "Specific heat")
    c = _positive(rho * cp, "Volumetric heat capacity")
    lam = _positive(material.thermal_conductivity, "Thermal conductivity")
    if np.any(basis.vertices[:, 0] < 0.0):
        raise ValueError("Element radii must be nonnegative")
    if type(enabled) is not bool:
        raise ValueError("Enabled must be a boolean")
    h = element_size(basis)
    centroid = basis.vertices.mean(axis=0, keepdims=True)
    speed = float(np.linalg.norm(_velocity_samples(velocity, centroid)[0]))
    diffusivity = lam / c
    pe = peclet_number(speed, h, diffusivity)
    tau = stabilization_parameter(speed, h, diffusivity, time_step)
    if not enabled:
        tau = 0.0

    rule = triangle_quadrature(basis, order)
    n = basis.evaluate(rule.points)
    beta = _velocity_samples(velocity, rule.points) @ basis.gradients.T
    test = tau * rule.weights[:, None] * beta
    weighted_test = rule.points[:, 0, None] * test

    mass = c * (weighted_test.T @ n)
    convection = c * (weighted_test.T @ beta)
    diffusion = -lam * np.outer(test.sum(axis=0), basis.gradients[:, 0])
    for array in (mass, convection, diffusion, weighted_test):
        array.setflags(write=False)
    return SUPGElement(mass, convection, diffusion, tau, pe, h, speed, rule.points, weighted_test)
