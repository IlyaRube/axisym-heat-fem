"""Verification of numerical sensitivity, mass lumping and linear solver experiments."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from experiments.numerical import (
    Case,
    case_config,
    cases,
    common_node_error,
    positive_offdiagonal,
    run_case,
    run_numerical,
    time_mass,
)
from scipy.sparse import csr_matrix

from axisym_heat_fem.assembly import assemble_system
from axisym_heat_fem.config import load_config
from axisym_heat_fem.solver import solve_transient

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "physical.toml"


def test_cases():
    config = load_config(CONFIG)
    variants = cases(config)
    assert len(variants) == 27
    assert len({c.name for c in variants}) == 27
    assert {c.nr for c in variants if c.name.startswith("flow_mesh_")} == {10, 20, 40, 80}
    for case in variants:
        derived = case_config(config, case)
        assert derived.time.end == config.time.end
        assert derived.boundary == config.boundary
        assert derived.material == config.material
        assert derived.time.steps * derived.time.step == 600
        if case.lumped:
            assert case.stabilization == "none"


def test_mass_lumping():
    config = load_config(CONFIG)
    config = replace(config, max_speed=0.0, stabilization="none")
    system = assemble_system(config)
    lumped = time_mass(system, lumped=True)
    assert lumped.nnz == system.mesh.node_count
    np.testing.assert_allclose(lumped.diagonal(), np.asarray(system.mass.sum(axis=1)).ravel())
    np.testing.assert_allclose(lumped.sum(), system.mass.sum())
    assert np.min(lumped.diagonal()) > 0
    moving = assemble_system(load_config(CONFIG))
    with pytest.raises(ValueError, match="requires SUPG"):
        time_mass(moving, lumped=True)


def test_coincident_nodes():
    fine = np.arange(25).reshape(5, 5)
    coarse = fine[::2, ::2].ravel()
    assert common_node_error(coarse, fine.ravel(), 2, 2, 4, 4) == 0
    assert common_node_error(coarse + 1, fine.ravel(), 2, 2, 4, 4) == 1
    with pytest.raises(ValueError, match="contain"):
        common_node_error(coarse, fine.ravel(), 3, 2, 4, 4)


def test_positive_offdiagonal():
    a = csr_matrix([[3.0, 0.1, -0.5], [-1, 4, 1e-16], [0.2, 0, 2]])
    assert positive_offdiagonal(a) == 2


def test_consistent_matches_main_solver():
    base = load_config(CONFIG)
    base = replace(base, time=replace(base.time, end=20.0))
    case = Case("reference", 20, 30, 1, 0.01, "supg")
    row, field, history, methods = run_case(base, case, bench=True, repeats=1)
    reference = solve_transient(base)
    np.testing.assert_allclose(field, reference.final_temperature, rtol=0, atol=1e-10)
    assert history.shape == (21, 4)
    assert abs(row["balance_residual_J"]) < 1e-6
    assert len(methods) == 5
    assert all(r["converged"] for r in methods)
    assert all(r["nodal_error_max_C"] < 1e-4 for r in methods)


def test_lumped_diffusion():
    base = load_config(CONFIG)
    base = replace(base, time=replace(base.time, end=60.0))
    case = Case("still", 20, 30, 1, 0, "none")
    consistent, _, _, _ = run_case(base, case)
    lumped, _, _, _ = run_case(base, replace(case, lumped=True))
    assert consistent["undershoot_C"] > 1
    assert lumped["undershoot_C"] < 1e-8
    assert lumped["positive_offdiag"] == 0
    assert lumped["min_row_sum"] > 0
    assert abs(lumped["balance_residual_J"]) < 1e-6


def test_exports(tmp_path):
    base = load_config(CONFIG)
    base = replace(
        base,
        mesh=replace(base.mesh, radial_divisions=2, vertical_divisions=2),
        time=replace(base.time, end=4.0),
        quadrature_order=16,
    )
    rows = run_numerical(base, tmp_path, repeats=1)
    assert len(rows) == 27
    assert all(abs(r["balance_residual_J"]) < 1e-6 for r in rows)
    assert len(list(tmp_path.iterdir())) == 9
    with (tmp_path / "linear_methods.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 25
    with (tmp_path / "reference_differences.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 14
    with np.load(tmp_path / "final_fields.npz", allow_pickle=False) as data:
        assert len(data.files) == 27
        for row in rows:
            assert data[row["case"]].shape == (row["nodes"],)
    for path in tmp_path.glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_invalid_options(tmp_path):
    base = load_config(CONFIG)
    with pytest.raises(ValueError, match="physical heating"):
        run_numerical(replace(base, source_value=-1), tmp_path)
    with pytest.raises(ValueError, match="even"):
        cases(replace(base, mesh=replace(base.mesh, radial_divisions=3)))
    with pytest.raises(ValueError, match="whole number"):
        case_config(base, Case("bad", 20, 30, 7, 0, "none"))
