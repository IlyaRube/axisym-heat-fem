"""Local axisymmetric Neumann and Robin terms on two-node boundary edges."""

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from axisym_heat_fem.quadrature import edge_quadrature, interval_quadrature

FloatArray = NDArray[np.float64]
BoundaryField = float | Callable[[FloatArray, float], ArrayLike]


def _edge(vertices: ArrayLike) -> tuple[FloatArray, float]:
    points = np.asarray(vertices, dtype=np.float64)
    if points.shape != (2, 2) or not np.all(np.isfinite(points)):
        raise ValueError("Edge vertices must have shape (2, 2) and be finite")
    if np.any(points[:, 0] < 0):
        raise ValueError("Edge radii must be nonnegative")
    length = float(np.linalg.norm(points[1] - points[0]))
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Edge length must be finite and positive")
    return points, length


def _alpha(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0:
        raise ValueError("Heat transfer coefficient must be finite and nonnegative")
    return float(value)


def local_robin_matrix(vertices: ArrayLike, alpha: float) -> FloatArray:
    """Integrate alpha*N_i*N_j*r exactly for constant alpha; omit 2*pi."""
    points, length = _edge(vertices)
    coefficient = _alpha(alpha)
    r1, r2 = points[:, 0]
    return (coefficient * length / 12) * np.array([[3 * r1 + r2, r1 + r2], [r1 + r2, r1 + 3 * r2]])


def local_neumann_vector(
    vertices: ArrayLike,
    flux: BoundaryField,
    time: float = 0.0,
    order: int = 6,
) -> FloatArray:
    """Integrate inward signed flux q*N_i*r; callable is flux(points, time)."""
    points, length = _edge(vertices)
    if not math.isfinite(time):
        raise ValueError("Time must be finite")
    if type(order) is not int or order < 1:
        raise ValueError("Quadrature order must be a positive integer")
    if not callable(flux):
        value = float(flux)
        if not math.isfinite(value):
            raise ValueError("Boundary field must be finite")
        radii = points[:, 0]
        return (value * length / 6) * (radii.sum() + radii)

    rule = edge_quadrature(points, order, radial_weight=True)
    s = interval_quadrature(order).points
    shape = np.column_stack((1.0 - s, s))
    values = np.asarray(flux(rule.points, time), dtype=np.float64)
    if values.ndim == 0:
        values = np.full(rule.weights.shape, values)
    if values.shape != rule.weights.shape or not np.all(np.isfinite(values)):
        raise ValueError("Boundary field must return a finite scalar or one value per point")
    return shape.T @ (rule.weights * values)


def local_robin_vector(
    vertices: ArrayLike,
    alpha: float,
    ambient_temperature: BoundaryField,
    time: float = 0.0,
    order: int = 6,
) -> FloatArray:
    """Integrate alpha*u_env*N_i*r; alpha is constant and u_env may vary."""
    coefficient = _alpha(alpha)
    return coefficient * local_neumann_vector(vertices, ambient_temperature, time, order)
