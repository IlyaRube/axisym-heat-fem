"""Linear P1 shape functions on positively oriented meridional triangles."""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _points(value: ArrayLike, name: str) -> FloatArray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 0 or points.shape[-1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain finite coordinates with shape (..., 2)")
    return points


def reference_basis(points: ArrayLike) -> FloatArray:
    """Evaluate (1-p-q, p, q) at reference points of shape (..., 2)."""
    points = _points(points, "Reference points")
    p, q = points[..., 0], points[..., 1]
    return np.stack((1.0 - p - q, p, q), axis=-1)


@dataclass(frozen=True, slots=True)
class TriangleBasis:
    """Affine geometry and P1 basis; gradient rows correspond to local nodes."""

    vertices: FloatArray
    jacobian: FloatArray
    inverse_jacobian: FloatArray
    determinant: float
    gradients: FloatArray

    @property
    def area(self) -> float:
        return self.determinant / 2.0

    @classmethod
    def from_vertices(cls, vertices: ArrayLike) -> Self:
        """Construct from three finite (r, z) vertices in CCW order."""
        vertices = _points(vertices, "Vertices").copy()
        if vertices.shape != (3, 2):
            raise ValueError("Vertices must have shape (3, 2)")

        jacobian = (vertices[1:] - vertices[0]).T.copy()
        determinant = float(np.linalg.det(jacobian))
        if not np.isfinite(determinant) or determinant <= 0.0 or determinant / 2.0 == 0.0:
            raise ValueError("Triangle must be nondegenerate and counterclockwise")
        try:
            inverse = np.linalg.inv(jacobian)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Triangle Jacobian is singular") from exc
        reference_gradients = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        gradients = reference_gradients @ inverse
        if not np.all(np.isfinite(gradients)):
            raise ValueError("Triangle gradients must be finite")

        for array in (vertices, jacobian, inverse, gradients):
            array.setflags(write=False)
        return cls(vertices, jacobian, inverse, determinant, gradients)

    def to_physical(self, points: ArrayLike) -> FloatArray:
        """Map reference (p, q) points to physical (r, z) points."""
        return _points(points, "Reference points") @ self.jacobian.T + self.vertices[0]

    def to_reference(self, points: ArrayLike) -> FloatArray:
        """Map physical (r, z) points to reference (p, q) points."""
        return (_points(points, "Physical points") - self.vertices[0]) @ self.inverse_jacobian.T

    def evaluate(self, points: ArrayLike) -> FloatArray:
        """Evaluate P1 basis at physical points; outside points are extrapolated."""
        return reference_basis(self.to_reference(points))

    @staticmethod
    def _values(values: ArrayLike) -> FloatArray:
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (3,) or not np.all(np.isfinite(values)):
            raise ValueError("Nodal values must be three finite scalars")
        return values

    def interpolate(self, values: ArrayLike, points: ArrayLike) -> FloatArray | np.float64:
        """Interpolate a scalar field from three nodal values."""
        return self.evaluate(points) @ self._values(values)

    def field_gradient(self, values: ArrayLike) -> FloatArray:
        """Return the constant physical gradient (du/dr, du/dz)."""
        return self._values(values) @ self.gradients
