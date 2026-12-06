"""Reusable real sparse linear solvers for the fixed backward Euler operator."""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres, spilu, splu

from axisym_heat_fem.config import LinearSolverConfig

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LinearSolveResult:
    solution: FloatArray
    converged: bool
    info: int
    iterations: int
    residual_norm: float
    relative_residual: float
    tolerance: float
    elapsed_seconds: float


class LinearSolveError(RuntimeError):
    """Factorization failure or failure to meet the residual tolerance."""

    def __init__(self, message: str, result: LinearSolveResult | None = None):
        super().__init__(message)
        self.result = result


def _real(value: Real, name: str, *, allow_zero: bool = False) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        or (not allow_zero and value == 0)
    ):
        raise ValueError(f"Invalid {name}")
    return float(value)


def _integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"Invalid {name}")
    return int(value)


def _vector(values: ArrayLike, size: int, name: str) -> FloatArray:
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    array = np.asarray(raw, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return array


class LinearSolver:
    """Factorize once and solve multiple right-hand sides without changing A.

    GMRES counts inner iterations; BiCGSTAB counts SciPy callbacks (its final
    early-convergence update can occur without a callback). Direct solves count 0.
    ILU is optional for iterative methods and is not used for direct LU.
    """

    def __init__(
        self,
        matrix: csr_matrix,
        config: LinearSolverConfig,
        *,
        use_ilu: bool = True,
        ilu_drop_tol: float = 1e-4,
        ilu_fill_factor: float = 10.0,
        gmres_restart: int = 50,
    ) -> None:
        started = perf_counter()
        if not issparse(matrix) or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
            raise ValueError("A must be a nonempty square sparse matrix")
        if np.issubdtype(matrix.dtype, np.complexfloating):
            raise ValueError("A must be real")
        self._matrix = csr_matrix(matrix, dtype=np.float64, copy=True)
        self._matrix.sum_duplicates()
        self._matrix.eliminate_zeros()
        if not np.isfinite(self._matrix.data).all():
            raise ValueError("A must contain finite values")
        if config.method not in {"direct", "gmres", "bicgstab"}:
            raise ValueError("Unsupported method: use direct, gmres or bicgstab")
        self._method = config.method
        self._rtol = _real(config.relative_tolerance, "relative tolerance")
        self._atol = _real(config.absolute_tolerance, "absolute tolerance", allow_zero=True)
        self._maxiter = _integer(config.max_iterations, "maximum iterations")
        self._restart = min(_integer(gmres_restart, "GMRES restart"), self._matrix.shape[0])
        if not isinstance(use_ilu, bool):
            raise ValueError("use_ilu must be a bool")
        drop_tol = _real(ilu_drop_tol, "ILU drop tolerance", allow_zero=True)
        fill_factor = _real(ilu_fill_factor, "ILU fill factor")
        if fill_factor < 1.0:
            raise ValueError("ILU fill factor must be at least one")
        self._lu = None
        self._preconditioner = None
        try:
            if self._method == "direct":
                self._lu = splu(self._matrix.tocsc())
            elif use_ilu:
                ilu = spilu(self._matrix.tocsc(), drop_tol=drop_tol, fill_factor=fill_factor)
                self._preconditioner = LinearOperator(
                    self._matrix.shape, matvec=ilu.solve, dtype=np.float64
                )
        except RuntimeError as exc:
            raise LinearSolveError(f"LU/ILU factorization failed: {exc}") from exc
        self.setup_seconds = perf_counter() - started

    @property
    def method(self) -> str:
        return self._method

    @property
    def uses_ilu(self) -> bool:
        return self._preconditioner is not None

    def solve(
        self,
        rhs: ArrayLike,
        x0: ArrayLike | None = None,
        *,
        raise_on_failure: bool = True,
    ) -> LinearSolveResult:
        """Solve Ax=b and independently check the unpreconditioned residual."""
        n = self._matrix.shape[0]
        b = _vector(rhs, n, "Right-hand side")
        initial = None if x0 is None else _vector(x0, n, "Initial guess")
        b_norm = float(np.linalg.norm(b))
        tolerance = max(self._atol, self._rtol * b_norm)
        if not math.isfinite(tolerance):
            raise ValueError("Residual tolerance overflow")
        iterations = 0

        def count_iteration(_value: FloatArray | float) -> None:
            nonlocal iterations
            iterations += 1

        started = perf_counter()
        if self._lu is not None:
            x, info = self._lu.solve(b), 0
        elif self._method == "gmres":
            x, info = gmres(
                self._matrix,
                b,
                x0=initial,
                rtol=self._rtol,
                atol=self._atol,
                restart=self._restart,
                maxiter=self._maxiter,
                M=self._preconditioner,
                callback=count_iteration,
                callback_type="legacy",
            )
        else:
            x, info = bicgstab(
                self._matrix,
                b,
                x0=initial,
                rtol=self._rtol,
                atol=self._atol,
                maxiter=self._maxiter,
                M=self._preconditioner,
                callback=count_iteration,
            )
        x = np.asarray(x, dtype=np.float64)
        residual = float(np.linalg.norm(b - self._matrix @ x))
        relative = residual / b_norm if b_norm else (0.0 if residual == 0.0 else math.inf)
        converged = bool(
            info == 0 and np.isfinite(x).all() and math.isfinite(residual) and residual <= tolerance
        )
        x.setflags(write=False)
        result = LinearSolveResult(
            x,
            converged,
            int(info),
            iterations,
            residual,
            relative,
            tolerance,
            perf_counter() - started,
        )
        if not converged and raise_on_failure:
            raise LinearSolveError(
                f"{self._method} did not converge: info={info}, "
                f"residual={residual:.6e}, tolerance={tolerance:.6e}",
                result,
            )
        return result
