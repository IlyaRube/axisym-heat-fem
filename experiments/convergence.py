"""Independent spatial and temporal refinement studies for manufactured solutions."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from axisym_heat_fem.diagnostics import convergence_order
from experiments.analytical import make_case, result_row, run_case, write_rows


def study(name: str, *, temporal: bool = False) -> list[dict]:
    """Keep dt fixed for time-affine solutions, h fixed for spatial constants."""
    rows = []
    parameters = (4, 8, 16, 32) if not temporal else (4, 8, 16, 32, 64)
    key = "dt" if temporal else "h"
    for n in parameters:
        case = make_case(name, 8, 12, 1 / n) if temporal else make_case(name, n, 3 * n // 2, 0.25)
        result, error = run_case(case)
        row = result_row(case, result, error)
        row["order_l2"] = (
            convergence_order(rows[-1]["l2"], row["l2"], rows[-1][key], row[key]) if rows else None
        )
        rows.append(row)
        order = "-" if row["order_l2"] is None else f"{row['order_l2']:.4f}"
        print(f"{name:17s} {key}={row[key]:.6g} L2={row['l2']:.8e} p={order}")
    return rows


def plot_convergence(spatial: list[list[dict]], temporal: list[dict], output: Path) -> None:
    for groups, key, expected, filename in (
        (spatial, "h", 2, "spatial_convergence.png"),
        ([temporal], "dt", 1, "temporal_convergence.png"),
    ):
        figure = Figure(figsize=(7, 5), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        for rows in groups:
            x = np.array([row[key] for row in rows])
            y = np.array([row["l2"] for row in rows])
            ax.loglog(x, y, "o-", label=rows[0]["case"])
        x = np.array([row[key] for row in groups[0]])
        y0 = groups[0][0]["l2"]
        ax.loglog(x, y0 * (x / x[0]) ** expected, "--", label=f"Reference slope {expected}")
        ax.set_xlabel("Mesh size h (m)" if key == "h" else "Time step (s)")
        ax.set_ylabel("L2 error (K m$^{3/2}$)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        figure.savefig(output / filename, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/convergence"))
    args = parser.parse_args()
    spatial = [study(name) for name in ("stationary", "convection_none", "convection_supg")]
    temporal = study("temporal", temporal=True)
    write_rows(args.output / "spatial_convergence.csv", [row for group in spatial for row in group])
    write_rows(args.output / "temporal_convergence.csv", temporal)
    plot_convergence(spatial, temporal, args.output)
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
