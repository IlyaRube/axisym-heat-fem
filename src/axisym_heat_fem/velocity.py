"""Prescribed divergence-free circulation in an axisymmetric cylinder."""

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike, NDArray

from axisym_heat_fem.config import GeometryConfig, ProblemConfig

FloatArray = NDArray[np.float64]


def _unit_maximum(k: float) -> float:
    """Maximum speed for A=1 over the entire cylinder, not just mesh nodes."""
    k2 = k * k
    # With t=(r/R)^2 and y=sin(pi*z/H)^2, |v|^2/4 = B*y*(1-y)+D*y^2.
    # B <= k^2*(1/5)*(4/5)^4 and D <= 1.
    if k2 * 0.08192 <= 1.0:
        return 2.0

    # In the interior branch B>2D, maximizing over y yields B^2/(4*(B-D)).
    # Its stationary points in t are roots of the following polynomial.
    t = Polynomial([0.0, 1.0])
    polynomial = t * (1 - t) ** 2 * (1 - 5 * t)
    polynomial -= (2 / k2) * (1 - 3 * t) * (1 - 4 * t + 9 * t**2)
    maximum = 2.0  # Axis midpoint; the y=1 branch never exceeds this.
    for root in polynomial.roots():
        if abs(root.imag) > 1e-8 or not 0.0 < root.real < 1.0:
            continue
        x = float(root.real)
        b = k2 * x * (1 - x) ** 4
        d = (1 - x) ** 2 * (1 - 3 * x) ** 2
        if b > 2 * d:
            maximum = max(maximum, math.sqrt(b / (1 - d / b)))
    return maximum


@dataclass(frozen=True, slots=True)
class CirculationVelocity:
    """Steady analytic velocity; coordinates (r,z) and output (v_r,v_z), in SI."""

    geometry: GeometryConfig
    max_speed: float
    amplitude: float = field(init=False)

    def __post_init__(self) -> None:
        r, h = self.geometry.radius, self.geometry.height
        if not (math.isfinite(r) and r > 0 and math.isfinite(h) and h > 0):
            raise ValueError("Cylinder radius and height must be finite and positive")
        if isinstance(self.max_speed, bool) or not math.isfinite(self.max_speed):
            raise ValueError("Maximum speed must be finite and nonnegative")
        if self.max_speed < 0:
            raise ValueError("Maximum speed must be finite and nonnegative")
        k = math.pi * (r / h)
        if not math.isfinite(k * k):
            raise ValueError("Cylinder aspect ratio is too large")
        object.__setattr__(self, "amplitude", self.max_speed / _unit_maximum(k))

    @classmethod
    def from_config(cls, config: ProblemConfig) -> "CirculationVelocity":
        return cls(config.geometry, config.max_speed)

    def _coordinates(self, points: ArrayLike) -> tuple[FloatArray, FloatArray]:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != 2 or not np.all(np.isfinite(points)):
            raise ValueError("Points must be finite with shape (..., 2)")
        x = points[..., 0] / self.geometry.radius
        y = points[..., 1] / self.geometry.height
        # Permit round-off from affine element mappings, not physical extrapolation.
        tol = 32 * np.finfo(np.float64).eps
        if np.any((x < -tol) | (x > 1 + tol) | (y < -tol) | (y > 1 + tol)):
            raise ValueError("Points must lie inside the cylinder section")
        return np.clip(x, 0, 1), np.clip(y, 0, 1)

    def __call__(self, points: ArrayLike) -> FloatArray:
        """Evaluate one point or a batch of points, including the symmetry axis."""
        x, y = self._coordinates(points)
        k = math.pi * (self.geometry.radius / self.geometry.height)
        a = self.amplitude
        vr = (a * k) * x * (1 - x * x) ** 2 * np.sin(2 * np.pi * y)
        vz = (-2 * a) * (1 - x * x) * (1 - 3 * x * x) * np.sin(np.pi * y) ** 2
        # Enforce exact zero on horizontal boundaries despite sin(pi) round-off.
        horizontal = (y == 0) | (y == 1)
        return np.stack((np.where(horizontal, 0.0, vr), np.where(horizontal, 0.0, vz)), axis=-1)

    def streamfunction(self, points: ArrayLike) -> FloatArray | np.float64:
        """Evaluate psi in m^3/s with psi=0 on the boundary of the section."""
        x, y = self._coordinates(points)
        r = self.geometry.radius * x
        psi = -self.amplitude * r**2 * (1 - x * x) ** 2 * np.sin(np.pi * y) ** 2
        return np.where((y == 0) | (y == 1), 0.0, psi)
