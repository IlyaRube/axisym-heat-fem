"""Controlled numerical experiments for the physical axisymmetric heat problem."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.sparse import csr_matrix, diags

from axisym_heat_fem.assembly import GlobalSystem, assemble_system
from axisym_heat_fem.config import ProblemConfig, load_config
from axisym_heat_fem.diagnostics import condition_numbers
from axisym_heat_fem.linear_solver import LinearSolveError, LinearSolver


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    nr: int
    nz: int
    dt: float
    speed: float
    stabilization: str
    lumped: bool = False


def cases(base: ProblemConfig) -> tuple[Case, ...]:
    """Nested meshes and one-factor comparisons at a fixed physical duration."""
    nr, nz, dt = base.mesh.radial_divisions, base.mesh.vertical_divisions, base.time.step
    if nr % 2 or nz % 2:
        raise ValueError("Base mesh divisions must be even")
    result = []
    for scale in (0.5, 1, 2, 4):
        for name, speed, method in (("still", 0.0, "none"), ("flow", 0.01, "supg")):
            result.append(
                Case(
                    f"{name}_mesh_{int(nr * scale)}",
                    int(nr * scale),
                    int(nz * scale),
                    dt,
                    speed,
                    method,
                )
            )
    for factor in (0.25, 0.5, 2, 4):
        for name, speed, method in (("still", 0.0, "none"), ("flow", 0.01, "supg")):
            result.append(Case(f"{name}_dt_{dt * factor:g}", nr, nz, dt * factor, speed, method))
    for speed in (0.001, 0.01, 0.1, 1.0):
        for method in ("none", "supg"):
            if speed == 0.01 and method == "supg":
                continue
            result.append(Case(f"v_{speed:g}_{method}", nr, nz, dt, speed, method))
    for factor in (0.25, 1, 4):
        result.append(Case(f"lumped_still_{dt * factor:g}", nr, nz, dt * factor, 0.0, "none", True))
    result.append(Case("lumped_flow", nr, nz, dt, 0.01, "none", True))
    return tuple(result)


def case_config(base: ProblemConfig, case: Case) -> ProblemConfig:
    if not math.isfinite(case.dt) or case.dt <= 0:
        raise ValueError("Time step must be positive and finite")
    ratio = (base.time.end - base.time.start) / case.dt
    if ratio < 1 or not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-8):
        raise ValueError("Time interval must contain a whole number of steps")
    return replace(
        base,
        mesh=replace(base.mesh, radial_divisions=case.nr, vertical_divisions=case.nz),
        time=replace(base.time, step=case.dt),
        max_speed=case.speed,
        stabilization=case.stabilization,
        linear_solver=replace(base.linear_solver, method="direct"),
    )


def time_mass(system: GlobalSystem, *, lumped: bool) -> csr_matrix:
    """Row-sum lumping of the physical mass, only in the Galerkin experiment."""
    if not lumped:
        return system.effective_mass
    if system.supg_mass.nnz or system.supg_convection.nnz or system.supg_diffusion.nnz:
        raise ValueError("Mass lumping in this experiment requires SUPG to be disabled")
    return diags(np.asarray(system.mass.sum(axis=1)).ravel(), format="csr")


def positive_offdiagonal(matrix: csr_matrix) -> int:
    coo = matrix.tocoo()
    tolerance = 64 * np.finfo(float).eps * float(np.max(np.abs(coo.data)))
    return int(np.count_nonzero((coo.row != coo.col) & (coo.data > tolerance)))


def benchmark(
    matrix: csr_matrix,
    rhs: np.ndarray,
    initial: np.ndarray,
    config: ProblemConfig,
    *,
    repeats: int = 3,
) -> list[dict]:
    """Compare identical first-step systems; report failures without substituting LU."""
    if repeats < 1:
        raise ValueError("At least one repeat is required")
    reference = LinearSolver(matrix, replace(config.linear_solver, method="direct")).solve(rhs)
    rows = []
    for method, use_ilu in (
        ("direct", False),
        ("gmres", False),
        ("gmres", True),
        ("bicgstab", False),
        ("bicgstab", True),
    ):
        setups, solves, iterations, residuals, errors, infos = [], [], [], [], [], []
        success = True
        failure = ""
        for _ in range(repeats):
            try:
                solver = LinearSolver(
                    matrix, replace(config.linear_solver, method=method), use_ilu=use_ilu
                )
                result = solver.solve(rhs, x0=initial, raise_on_failure=False)
            except LinearSolveError as exc:
                success = False
                failure = str(exc)
                break
            setups.append(solver.setup_seconds)
            solves.append(result.elapsed_seconds)
            iterations.append(result.iterations)
            residuals.append(result.relative_residual)
            errors.append(float(np.max(np.abs(result.solution - reference.solution))))
            infos.append(result.info)
            success = success and result.converged
        rows.append(
            dict(
                method=method,
                ilu=use_ilu,
                converged=success,
                completed_repeats=len(solves),
                repeats=repeats,
                setup_median_s=median(setups) if setups else None,
                solve_median_s=median(solves) if solves else None,
                callbacks_median=median(iterations) if iterations else None,
                residual_max=max(residuals) if residuals else None,
                nodal_error_max_C=max(errors) if errors else None,
                info_codes=";".join(map(str, infos)),
                failure=failure,
            )
        )
    return rows


def run_case(
    base: ProblemConfig, case: Case, *, bench: bool = False, repeats: int = 3
) -> tuple[dict, np.ndarray, np.ndarray, list[dict]]:
    config = case_config(base, case)
    started = perf_counter()
    system = assemble_system(config)
    assembly_seconds = perf_counter() - started
    mass = time_mass(system, lumped=case.lumped)
    mass_dt = mass / case.dt
    matrix = (mass_dt + system.spatial).tocsr()
    matrix.eliminate_zeros()
    solver = LinearSolver(matrix, config.linear_solver)
    u = np.full(system.mesh.node_count, config.initial_temperature)
    initial = u.copy()
    weights = np.asarray(system.mass.sum(axis=0)).ravel()
    total_weight = float(weights.sum())
    global_min = float(u.min())
    min_time = config.time.start
    max_residual = 0.0
    loss, supplied = 0.0, 0.0
    history = [[config.time.start, global_min, float(u.max()), float(weights @ u / total_weight)]]
    loads = system.load_components()
    power_in = 2 * math.pi * float(loads.neumann.sum() + loads.volume.sum())
    rhs0 = mass_dt @ u + loads.total
    loop_start = perf_counter()
    for step in range(1, config.time.steps + 1):
        t = config.time.start + step * case.dt
        result = solver.solve(mass_dt @ u + loads.total, x0=u)
        u = result.solution
        minimum = float(u.min())
        if minimum < global_min:
            global_min, min_time = minimum, t
        mean = float(weights @ u / total_weight)
        history.append([t, minimum, float(u.max()), mean])
        loss += 2 * math.pi * case.dt * float((system.robin @ u - loads.robin).sum())
        supplied += power_in * case.dt
        max_residual = max(max_residual, result.relative_residual)
    loop_seconds = perf_counter() - loop_start
    stored = 2 * math.pi * float(weights @ (u - initial))
    centered = u - mean
    std = float(np.sqrt(max(0.0, centered @ (system.mass @ centered) / total_weight)))
    cond = condition_numbers(matrix, exact_two_norm=matrix.shape[0] <= 1000)
    row = dict(
        case=case.name,
        nr=case.nr,
        nz=case.nz,
        nodes=system.mesh.node_count,
        elements=system.mesh.element_count,
        dt_s=case.dt,
        steps=config.time.steps,
        speed_m_s=case.speed,
        stabilization=case.stabilization,
        lumped=case.lumped,
        h_m=math.hypot(system.mesh.radial_step, system.mesh.vertical_step),
        final_min_C=float(u.min()),
        final_mean_C=mean,
        final_max_C=float(u.max()),
        final_std_C=std,
        global_min_C=global_min,
        min_time_s=min_time,
        undershoot_C=max(0.0, config.initial_temperature - global_min),
        input_J=supplied,
        stored_J=stored,
        loss_J=loss,
        balance_residual_J=stored + loss - supplied,
        relative_residual_max=max_residual,
        peclet_max=float(system.peclet.max()),
        nnz=matrix.nnz,
        condition_1_est=cond.one_norm_estimate,
        condition_2=cond.two_norm,
        positive_offdiag=positive_offdiagonal(matrix),
        min_row_sum=float(np.asarray(matrix.sum(axis=1)).min()),
        min_diagonal=float(matrix.diagonal().min()),
        assembly_s=assembly_seconds,
        lu_setup_s=solver.setup_seconds,
        loop_s=loop_seconds,
    )
    methods = benchmark(matrix, rhs0, initial, config, repeats=repeats) if bench else []
    return row, u.copy(), np.asarray(history), methods


def common_node_error(
    coarse: np.ndarray, fine: np.ndarray, nr: int, nz: int, fine_nr: int, fine_nz: int
) -> float:
    """Maximum difference at coincident nodes, not an exact-solution error."""
    if fine_nr % nr or fine_nz % nz or fine_nr < nr or fine_nz < nz:
        raise ValueError("The fine grid must contain the coarse grid")
    sampled = fine.reshape(fine_nz + 1, fine_nr + 1)[:: fine_nz // nz, :: fine_nr // nr]
    return float(np.max(np.abs(coarse.reshape(nz + 1, nr + 1) - sampled)))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(output: Path, rows: list[dict], histories: dict, nr: int, dt: float) -> None:
    for mode, xkey, label in (
        ("mesh", "h_m", "Element diameter (m)"),
        ("time", "dt_s", "Time step (s)"),
    ):
        fig = Figure(figsize=(9, 4.5), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        for group in ("still", "flow"):
            chosen = [
                r
                for r in rows
                if r["case"].startswith(group + "_mesh_") and (mode == "mesh" or r["nr"] == nr)
            ]
            if mode == "time":
                chosen += [r for r in rows if r["case"].startswith(group + "_dt_")]
            chosen.sort(key=lambda r: r[xkey])
            for ax, ykey, ylabel in zip(
                axes,
                ("undershoot_C", "final_max_C"),
                ("Global undershoot (°C)", "Final maximum (°C)"),
                strict=True,
            ):
                ax.plot([r[xkey] for r in chosen], [r[ykey] for r in chosen], "o-", label=group)
                ax.set(xscale="log", xlabel=label, ylabel=ylabel)
                ax.grid(alpha=0.25)
                ax.legend()
        fig.savefig(output / f"{mode}_sensitivity.png", dpi=160)
        fig.clear()
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for name in (
        f"still_mesh_{nr}",
        f"lumped_still_{dt:g}",
        "v_0.01_none",
        "lumped_flow",
        f"flow_mesh_{nr}",
    ):
        hist = histories[name]
        ax.plot(hist[:, 0], hist[:, 1], label=name)
    ax.set(xlabel="Time (s)", ylabel="Minimum temperature (°C)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(output / "mass_and_supg.png", dpi=160)
    fig.clear()


def run_numerical(
    base: ProblemConfig, output: Path, *, plots: bool = True, repeats: int = 3
) -> list[dict]:
    if (
        base.source_value < 0
        or base.boundary.heating_power < 0
        or min(base.boundary.wall.ambient_temperature, base.boundary.top.ambient_temperature)
        < base.initial_temperature
    ):
        raise ValueError("Expected the physical heating problem")
    if repeats < 1:
        raise ValueError("At least one repeat is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    nr, nz, dt = base.mesh.radial_divisions, base.mesh.vertical_divisions, base.time.step
    rows, methods, fields, histories = [], [], {}, {}
    bench_names = {
        f"flow_mesh_{nr // 2}",
        f"flow_mesh_{nr}",
        f"flow_mesh_{nr * 2}",
        f"still_mesh_{nr}",
        "v_1_supg",
    }
    for case in cases(base):
        row, u, hist, bench = run_case(base, case, bench=case.name in bench_names, repeats=repeats)
        rows.append(row)
        fields[case.name], histories[case.name] = u, hist
        methods.extend(dict(case=case.name, nodes=row["nodes"], **r) for r in bench)
        print(
            f"{case.name:22s} min={row['global_min_C']:.6f} "
            f"max={row['final_max_C']:.6f} cond1={row['condition_1_est']:.5g}",
            flush=True,
        )
    differences = []
    for group in ("still", "flow"):
        for row in rows:
            name = row["case"]
            if name.startswith(group + "_mesh_"):
                reference = f"{group}_mesh_{nr * 4}"
                if name != reference:
                    error = common_node_error(
                        fields[name], fields[reference], row["nr"], row["nz"], nr * 4, nz * 4
                    )
                    differences.append(
                        dict(
                            case=name,
                            reference=reference,
                            study="mesh",
                            max_common_node_difference_C=error,
                        )
                    )
            if name.startswith(group + "_dt_") or name == f"{group}_mesh_{nr}":
                reference = f"{group}_dt_{dt * 0.25:g}"
                if name != reference:
                    error = float(np.max(np.abs(fields[name] - fields[reference])))
                    differences.append(
                        dict(
                            case=name,
                            reference=reference,
                            study="time",
                            max_common_node_difference_C=error,
                        )
                    )
    (output / "configuration.json").write_text(
        json.dumps(
            {
                "base": asdict(base),
                "cases": [asdict(c) for c in cases(base)],
                "benchmark_repeats": repeats,
            },
            default=str,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(output / "numerical.csv", rows)
    write_csv(output / "linear_methods.csv", methods)
    write_csv(output / "reference_differences.csv", differences)
    np.savez_compressed(output / "final_fields.npz", **fields)
    np.savez_compressed(output / "histories.npz", **histories)
    if plots:
        plot_results(output, rows, histories, nr, dt)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/physical.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/numerical"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run_numerical(
        load_config(args.config), args.output, plots=not args.no_plots, repeats=args.repeats
    )
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
