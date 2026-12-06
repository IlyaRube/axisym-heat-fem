"""Error norms, convergence, matrix diagnostics and discrete energy balance."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu

from axisym_heat_fem.basis import TriangleBasis
from axisym_heat_fem.elements import SourceField
from axisym_heat_fem.mesh import Mesh
from axisym_heat_fem.quadrature import triangle_quadrature
from axisym_heat_fem.solver import TransientResult

FloatArray = NDArray[np.float64]


def _samples(values: ArrayLike, count: int, *, broadcast: bool = False) -> FloatArray:
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError("Temperature values must be real")
    array = np.asarray(raw, dtype=np.float64)
    if broadcast and array.ndim == 0:
        array = np.full(count, float(array))
    if array.shape != (count,) or not np.isfinite(array).all():
        raise ValueError("Expected finite values, one per point")
    return array


@dataclass(frozen=True, slots=True)
class ErrorNorms:
    l2: float
    relative_l2: float
    volume_rmse: float
    nodal_linf: float
    quadrature_linf: float


def error_norms(
    mesh: Mesh,
    temperatures: ArrayLike,
    exact: SourceField,
    time: float = 0.0,
    order: int = 6,
) -> ErrorNorms:
    """Physical 3D L2 norms; maxima are sampled, not certified suprema."""
    if not math.isfinite(time):
        raise ValueError("Time must be finite")
    u = _samples(temperatures, mesh.node_count)

    def evaluate(points: FloatArray) -> FloatArray:
        values = exact(points, time) if callable(exact) else exact
        return _samples(values, len(points), broadcast=True)

    nodal = float(np.max(np.abs(u - evaluate(mesh.nodes))))
    error_sq = exact_sq = volume = maximum = 0.0
    for ids in mesh.elements:
        basis = TriangleBasis.from_vertices(mesh.nodes[ids])
        q = triangle_quadrature(basis, order, radial_weight=True)
        truth = evaluate(q.points)
        error = basis.interpolate(u[ids], q.points) - truth
        error_sq += float(q.integrate(error**2))
        exact_sq += float(q.integrate(truth**2))
        volume += float(q.weights.sum())
        maximum = max(maximum, float(np.max(np.abs(error))))
    l2 = math.sqrt(2 * math.pi * error_sq)
    relative = (
        math.sqrt(error_sq / exact_sq) if exact_sq > 0 else (0.0 if error_sq == 0 else math.inf)
    )
    return ErrorNorms(l2, relative, math.sqrt(error_sq / volume), nodal, maximum)


def convergence_order(
    coarse_error: float, fine_error: float, coarse_h: float, fine_h: float
) -> float:
    """Observed order for decreasing resolution parameters and positive errors."""
    values = (coarse_error, fine_error, coarse_h, fine_h)
    if not all(math.isfinite(x) and x > 0 for x in values) or coarse_h <= fine_h:
        raise ValueError("Errors must be positive and coarse_h must exceed fine_h")
    return (math.log(coarse_error) - math.log(fine_error)) / (math.log(coarse_h) - math.log(fine_h))


def _matrix(matrix: csr_matrix) -> csr_matrix:
    if not issparse(matrix) or np.iscomplexobj(matrix.data):
        raise ValueError("Expected a real sparse matrix")
    a = csr_matrix(matrix, dtype=np.float64, copy=True)
    if min(a.shape) < 1 or not np.isfinite(a.data).all():
        raise ValueError("Matrix must be nonempty and finite")
    a.sum_duplicates()
    a.eliminate_zeros()
    return a


@dataclass(frozen=True, slots=True)
class MatrixStatistics:
    rows: int
    columns: int
    nnz: int
    density: float
    csr_bytes: int
    dense_bytes: int

    @property
    def sparsity(self) -> float:
        return 1.0 - self.density


def matrix_statistics(matrix: csr_matrix) -> MatrixStatistics:
    a = _matrix(matrix)
    rows, cols = a.shape
    return MatrixStatistics(
        rows,
        cols,
        a.nnz,
        a.nnz / (rows * cols),
        a.data.nbytes + a.indices.nbytes + a.indptr.nbytes,
        rows * cols * 8,
    )


@dataclass(frozen=True, slots=True)
class ConditionNumbers:
    one_norm_estimate: float
    two_norm: float | None


def condition_numbers(
    matrix: csr_matrix, *, exact_two_norm: bool = False, dense_limit: int = 1000
) -> ConditionNumbers:
    """Estimate kappa_1 via sparse LU; optionally compute kappa_2 by dense SVD."""
    a = _matrix(matrix)
    n, m = a.shape
    if n != m:
        raise ValueError("Condition diagnostics require a square matrix")
    if type(dense_limit) is not int or dense_limit < 1:
        raise ValueError("Dense limit must be a positive integer")
    if exact_two_norm and n > dense_limit:
        raise ValueError("Matrix exceeds the dense SVD size limit")
    try:
        lu = splu(a.tocsc())
    except RuntimeError as exc:
        if "singular" not in str(exc).lower():
            raise
        return ConditionNumbers(math.inf, math.inf if exact_two_norm else None)
    inverse = LinearOperator(
        a.shape,
        matvec=lu.solve,
        matmat=lu.solve,
        rmatvec=lambda x: lu.solve(x, trans="T"),
        rmatmat=lambda x: lu.solve(x, trans="T"),
        dtype=np.float64,
    )
    a_norm = float(np.asarray(abs(a).sum(axis=0)).max())
    estimate = a_norm * float(onenormest(inverse))
    two = float(np.linalg.cond(a.toarray(), p=2)) if exact_two_norm else None
    return ConditionNumbers(estimate, two)


@dataclass(frozen=True, slots=True)
class PecletStatistics:
    minimum: float
    maximum: float
    mean: float
    count_above_one: int
    fraction_above_one: float


def peclet_statistics(values: ArrayLike) -> PecletStatistics:
    pe = np.asarray(values, dtype=np.float64)
    if pe.ndim != 1 or pe.size == 0 or not np.isfinite(pe).all() or np.any(pe < 0):
        raise ValueError("Expected a nonempty vector of finite nonnegative Peclet numbers")
    count = int(np.count_nonzero(pe > 1))
    return PecletStatistics(
        float(pe.min()), float(pe.max()), float(pe.mean()), count, count / pe.size
    )


@dataclass(frozen=True, slots=True)
class TemperatureBounds:
    minimum: float
    maximum: float
    undershoot: float
    overshoot: float | None


def temperature_bounds(
    result: TransientResult, *, lower: float, upper: float | None = None
) -> TemperatureBounds:
    """Check nodal extrema on all time steps, including the initial field."""
    if not math.isfinite(lower) or (
        upper is not None and (not math.isfinite(upper) or upper < lower)
    ):
        raise ValueError("Invalid temperature bounds")
    minimum = min(
        float(result.temperatures[0].min()), min(s.minimum_temperature for s in result.statistics)
    )
    maximum = max(
        float(result.temperatures[0].max()), max(s.maximum_temperature for s in result.statistics)
    )
    return TemperatureBounds(
        minimum,
        maximum,
        max(0.0, lower - minimum),
        None if upper is None else max(0.0, maximum - upper),
    )


@dataclass(frozen=True, slots=True)
class EnergyBalance:
    times: FloatArray
    stored_energy: FloatArray
    neumann_energy: FloatArray
    volume_energy: FloatArray
    robin_loss: FloatArray
    step_power_residual: FloatArray

    @property
    def residual(self) -> FloatArray:
        return self.stored_energy - self.neumann_energy - self.volume_energy + self.robin_loss

    @property
    def max_power_residual(self) -> float:
        return float(np.max(np.abs(self.step_power_residual)))


def energy_balance(result: TransientResult) -> EnergyBalance:
    """Physical balance for impermeable, divergence-free flow using every time layer.

    Signed Neumann and volume energies are positive for input; Robin loss is
    positive for heat leaving the domain. Integrate with backward Euler samples.
    For custom open or compressible velocity fields, additional terms may be needed.
    """
    system = result.system
    dt = system.time_step
    times = result.times
    expected = np.asarray([times[0], *(s.time for s in result.statistics)])
    if times.shape != expected.shape or not np.allclose(times, expected, rtol=0, atol=dt * 1e-8):
        raise ValueError("Energy balance requires every time layer; set save_interval <= time_step")
    weights = 2 * math.pi * np.asarray(system.mass.sum(axis=0)).ravel()
    stored = (result.temperatures - result.temperatures[0]) @ weights
    pn, pv, pr = np.empty((3, result.step_count))
    for i, (t, u) in enumerate(zip(times[1:], result.temperatures[1:], strict=True)):
        loads = system.load_components(float(t))
        pn[i] = 2 * math.pi * loads.neumann.sum()
        pv[i] = 2 * math.pi * loads.volume.sum()
        pr[i] = 2 * math.pi * (np.sum(system.robin @ u) - loads.robin.sum())
    residual = (np.diff(result.temperatures, axis=0) @ weights) / dt - pn - pv + pr
    arrays = (stored, *(np.concatenate(([0.0], np.cumsum(p * dt))) for p in (pn, pv, pr)), residual)
    for array in arrays:
        array.setflags(write=False)
    return EnergyBalance(times, *arrays)
