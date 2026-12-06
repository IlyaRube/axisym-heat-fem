"""Gauss-Legendre quadrature on intervals and Duffy quadrature on triangles."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike, NDArray

from axisym_heat_fem.basis import TriangleBasis

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class QuadratureRule:
    """Quadrature points and weights; the first axis indexes quadrature nodes."""

    points: FloatArray
    weights: FloatArray

    def integrate(self, values: ArrayLike) -> FloatArray | np.float64:
        """Integrate scalar, vector or matrix samples along their first axis."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 0 or values.shape[0] != self.weights.size:
            raise ValueError("Values must have one sample per quadrature point")
        if not np.all(np.isfinite(values)):
            raise ValueError("Quadrature values must be finite")
        return np.tensordot(self.weights, values, axes=(0, 0))


def _rule(points: FloatArray, weights: FloatArray) -> QuadratureRule:
    points = np.array(points, dtype=np.float64, copy=True)
    weights = np.array(weights, dtype=np.float64, copy=True)
    points.setflags(write=False)
    weights.setflags(write=False)
    return QuadratureRule(points, weights)


def _validate_order(order: int) -> None:
    if type(order) is not int or order < 1:
        raise ValueError("Quadrature order must be a positive integer")


@lru_cache(maxsize=32)
def _unit_rule(order: int) -> QuadratureRule:
    points, weights = leggauss(order)
    return _rule((points + 1.0) / 2.0, weights / 2.0)


def interval_quadrature(order: int = 6) -> QuadratureRule:
    """Gauss-Legendre rule on [0, 1]; points have shape (order,)."""
    _validate_order(order)
    return _unit_rule(order)


@lru_cache(maxsize=32)
def _reference_rule(order: int) -> QuadratureRule:
    rule = interval_quadrature(order)
    a, b = np.meshgrid(rule.points, rule.points, indexing="ij")
    wa, wb = np.meshgrid(rule.weights, rule.weights, indexing="ij")
    points = np.column_stack((a.ravel(), ((1.0 - a) * b).ravel()))
    weights = (wa * wb * (1.0 - a)).ravel()
    return _rule(points, weights)


def reference_triangle_quadrature(order: int = 6) -> QuadratureRule:
    """Duffy rule on p >= 0, q >= 0, p + q <= 1; weights sum to 1/2."""
    _validate_order(order)
    return _reference_rule(order)


def _radial_weights(points: FloatArray, weights: FloatArray) -> FloatArray:
    if np.any(points[:, 0] < 0.0):
        raise ValueError("Radial coordinates must be nonnegative")
    return weights * points[:, 0]


def triangle_quadrature(
    basis: TriangleBasis, order: int = 6, *, radial_weight: bool = False
) -> QuadratureRule:
    """Map to a physical triangle; optionally include r, never 2*pi."""
    reference = reference_triangle_quadrature(order)
    points = basis.to_physical(reference.points)
    weights = basis.determinant * reference.weights
    if radial_weight:
        weights = _radial_weights(points, weights)
    return _rule(points, weights)


def edge_quadrature(
    vertices: ArrayLike, order: int = 6, *, radial_weight: bool = False
) -> QuadratureRule:
    """Integrate along a physical edge, independently of vertex orientation."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.shape != (2, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("Edge vertices must have shape (2, 2) and be finite")
    delta = vertices[1] - vertices[0]
    length = float(np.linalg.norm(delta))
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("Edge length must be finite and positive")
    reference = interval_quadrature(order)
    points = vertices[0] + reference.points[:, None] * delta
    weights = length * reference.weights
    if radial_weight:
        weights = _radial_weights(points, weights)
    return _rule(points, weights)
