"""The metric tape a run writes (``tape.csv``), checked against its declared
columns and against values recomputed independently of the run."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity

import yaml

from odil_wave import (
    HelmholtzSolver,
    Regulariser,
    VelocityModel,
    WaveEquation,
    Wavefield,
)
from odil_wave.experiment import build_problem, deep_merge, resolve_config
from odil_wave.experiment.experiment_figures import FINAL_METRICS, OVERLAY_METRICS
from odil_wave.experiment.health import GRAD_NORMS
from odil_wave.experiment.postprocess import CONTRIBUTION_METRICS
from odil_wave.experiment.tape import (
    COLUMNS,
    TAPE_COLUMNS,
    MetricTape,
    load_tape,
    rows_by_band,
)

import main
from conftest import TINY_RUN_CONFIG


EXPECTED_COLUMNS = [
    "run_id",
    "band_index",
    "iter",
    "iter_total",
    "lbfgs_iter",
    "wall_s",
    "n_evaluations",
    "loss_total",
    "pde_term",
    "data_term",
    "reg_term",
    "box_term",
    "rel_data_residual",
    "pde_rel_residual",
    "rel_wavefield_error",
    "rel_model_update",
    "rmse_brain",
    "bias_brain",
    "rmse_skull",
    "bias_skull",
    "ssim_brain",
    "c_min",
    "c_max",
    "sat_frac",
    "grad_u_norm",
    "grad_z_norm",
]


def read_tape(run_dir: Path) -> tuple:
    """``(header, rows)``; a row maps column -> float, or None for an empty cell."""
    with open(run_dir / "tape.csv", newline="") as f:
        reader = csv.DictReader(f)
        rows = [
            {
                k: (None if v == "" else (v if k == "run_id" else float(v)))
                for k, v in r.items()
            }
            for r in reader
        ]
        return reader.fieldnames, rows


def band_rows(rows: list, band_index: int) -> list:
    return [r for r in rows if r["band_index"] == band_index]


# --------------------------------------------------------------------------- #
# Columns and rows
# --------------------------------------------------------------------------- #
def test_tape_has_exactly_the_declared_columns(tiny_two_band_run):
    header, _ = read_tape(tiny_two_band_run.run_dir)
    assert header == EXPECTED_COLUMNS


def test_every_column_says_what_it_measures():
    """The column docs are the tape's only reference; none may be blank."""
    assert all(c.doc.strip() for c in COLUMNS)


def test_only_a_start_rows_model_update_is_empty(tiny_two_band_run):
    """Every cell is written; the one null is rel_model_update on a start row."""
    _, rows = read_tape(tiny_two_band_run.run_dir)
    for r in rows:
        empty = {k for k, v in r.items() if v is None}
        assert empty == ({"rel_model_update"} if r["iter"] == 0 else set()), r


def test_each_band_has_a_start_row_and_a_row_per_outer_step(tiny_two_band_run):
    """n_iter = 3: a start row and a row at each of the 3 log points, per band;
    iter_total runs on across bands."""
    _, rows = read_tape(tiny_two_band_run.run_dir)
    assert {r["run_id"] for r in rows} == {"two_band"}
    assert [r["band_index"] for r in rows] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [r["iter"] for r in rows] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [r["iter_total"] for r in rows] == [0, 1, 2, 3, 3, 4, 5, 6]
    wall = [r["wall_s"] for r in rows]
    assert wall == sorted(wall) and wall[0] > 0


def test_lbfgs_iter_counts_each_bands_lbfgs_iterations(tiny_two_band_run):
    """From 0 at a band's start row, non-decreasing, at most inner_max_iter
    per outer step."""
    _, rows = read_tape(tiny_two_band_run.run_dir)
    inner = tiny_two_band_run.config.optimiser.inner_max_iter
    for b in (0, 1):
        lbfgs = [r["lbfgs_iter"] for r in band_rows(rows, b)]
        assert lbfgs[0] == 0
        assert lbfgs == sorted(lbfgs)
        assert 0 < lbfgs[-1] <= 3 * inner


def test_load_tape_reads_each_column_as_its_type(tiny_two_band_run):
    rows = load_tape(tiny_two_band_run.run_dir)
    assert rows
    for row in rows:
        assert list(row) == EXPECTED_COLUMNS
        for column in COLUMNS:
            v = row[column.name]
            assert v is None or type(v) is column.type, (column.name, v)


def test_load_tape_refuses_an_unknown_column(tmp_path):
    (tmp_path / "tape.csv").write_text(",".join([*TAPE_COLUMNS, "extra"]) + "\n")
    with pytest.raises(ValueError, match="extra"):
        load_tape(tmp_path)


def test_load_tape_reads_a_column_the_file_predates_as_empty(
    tiny_two_band_run, tmp_path
):
    with open(tiny_two_band_run.run_dir / "tape.csv", newline="") as f:
        old = [
            {k: v for k, v in r.items() if k != "box_term"} for r in csv.DictReader(f)
        ]
    with open(tmp_path / "tape.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(old[0]))
        writer.writeheader()
        writer.writerows(old)
    rows = load_tape(tmp_path)
    assert len(rows) == len(old)
    assert {r["box_term"] for r in rows} == {None}
    assert set(rows[0]) == set(TAPE_COLUMNS)


@pytest.mark.parametrize("change", ["unknown", "missing"])
def test_a_row_without_exactly_the_tape_columns_is_refused(
    tiny_two_band_run, tmp_path, change
):
    row = load_tape(tiny_two_band_run.run_dir)[-1]
    if change == "unknown":
        row["extra"] = 1.0
    else:
        del row["ssim_brain"]
    problem = build_problem(resolve_config(TINY_RUN_CONFIG))
    tape = MetricTape(tmp_path / "tape.csv", run_id="x", problem=problem)
    with pytest.raises(ValueError, match="extra" if change == "unknown" else "ssim"):
        tape.append(row)
    assert (tmp_path / "tape.csv").read_text().count("\n") == 1  # header only


def test_rows_by_band_groups_in_band_order(tiny_two_band_run):
    bands = rows_by_band(load_tape(tiny_two_band_run.run_dir))
    assert [[r["band_index"] for r in rows] for rows in bands] == [[0] * 4, [1] * 4]


def test_figures_and_health_rules_name_only_tape_columns():
    named = (
        [column for column, _ in FINAL_METRICS + OVERLAY_METRICS]
        + CONTRIBUTION_METRICS
        + list(GRAD_NORMS)
    )
    assert set(named) <= set(TAPE_COLUMNS)


def band_summaries(run_dir: Path) -> list:
    return [
        json.loads((p / "band_summary.json").read_text())
        for p in sorted((run_dir / "bands").iterdir())
        if p.is_dir()
    ]


def test_n_evaluations_is_cumulative_over_the_run(tiny_two_band_run):
    """Each band's closures add on; band 1 starts where band 0 ended."""
    run_dir = tiny_two_band_run.run_dir
    _, rows = read_tape(run_dir)
    closures = [s["optimiser_result"]["n_evaluations"] for s in band_summaries(run_dir)]
    assert all(n > 0 for n in closures)
    b0, b1 = band_rows(rows, 0), band_rows(rows, 1)
    assert b0[0]["n_evaluations"] == 0
    assert b0[-1]["n_evaluations"] == closures[0]
    assert b1[0]["n_evaluations"] == closures[0] > 0
    assert b1[-1]["n_evaluations"] == closures[0] + closures[1]
    counts = [r["n_evaluations"] for r in rows]
    assert counts == sorted(counts)


def test_summaries_report_the_tape_at_the_final_iterate(tiny_two_band_run):
    run_dir = tiny_two_band_run.run_dir
    _, rows = read_tape(run_dir)
    summaries = band_summaries(run_dir)
    for b, summary in enumerate(summaries):
        assert summary["start_metrics"] == pytest.approx(band_rows(rows, b)[0])
        assert summary["final_metrics"] == pytest.approx(band_rows(rows, b)[-1])
    run_summary = json.loads((run_dir / "run_summary.json").read_text())
    metrics = run_summary["metrics_summary"]
    assert metrics["start_metrics"] == pytest.approx(rows[0])
    assert metrics["final_metrics"] == pytest.approx(rows[-1])
    assert metrics["per_band"] == [s["final_metrics"] for s in summaries]


# --------------------------------------------------------------------------- #
# Independent recomputation
# --------------------------------------------------------------------------- #
def regions(problem) -> tuple:
    """Interior ``(c*, brain, skull)`` of the truth model, as numpy."""
    _, brain, skull = problem.truth_velocity.skull_region_masks()
    sl = problem.grid.interior_slice
    return (
        problem.truth_velocity.c[sl].numpy().astype(np.float64),
        brain[sl].numpy(),
        skull[sl].numpy(),
    )


def expected_model_error(problem, c_full: np.ndarray) -> dict:
    """Region RMSE / bias, the agreed brain-region SSIM and the c extremes of a
    full-grid velocity."""
    truth, brain, skull = regions(problem)
    c = np.asarray(c_full)[problem.grid.interior_slice].astype(np.float64)
    sigma = problem.cfg.metrics.ssim.sigma / problem.grid.dx  # cells
    win = 2 * int(3.5 * sigma + 0.5) + 1  # skimage truncates at 3.5 sigma
    _, ssim_map = structural_similarity(
        c,
        truth,
        win_size=win,
        gaussian_weights=True,
        sigma=sigma,
        use_sample_covariance=False,
        data_range=float(truth[brain].max() - truth[brain].min()),
        full=True,
    )
    eroded = ndi.binary_erosion(brain, structure=np.ones((win, win), dtype=bool))
    assert eroded.any()
    diff = c - truth
    return {
        "rmse_brain": np.sqrt(np.mean(diff[brain] ** 2)),
        "bias_brain": np.mean(diff[brain]),
        "rmse_skull": np.sqrt(np.mean(diff[skull] ** 2)),
        "bias_skull": np.mean(diff[skull]),
        "ssim_brain": ssim_map[eroded].mean(),
        "c_min": c.min(),
        "c_max": c.max(),
    }


def saved_final_model(band_dir: Path, problem) -> np.ndarray:
    """A band's saved final model (interior, in ``arrays.npz``) padded to the
    full grid with its edge replicated into the PML."""
    with np.load(band_dir / "arrays.npz") as saved:
        c = saved["c"]
    return np.pad(c, problem.grid.pml_width, mode="edge")


def band_start_models(run_dir: Path, problem) -> list:
    """Full-grid starting model of each band: the init model, then the saved
    final model of the band before."""
    band_dirs = sorted(p for p in (run_dir / "bands").iterdir() if p.is_dir())
    c0 = problem.init_velocity.c.numpy()
    return [c0] + [saved_final_model(d, problem) for d in band_dirs[:-1]]


def final_band_dir(run_dir: Path) -> Path:
    """The last band's directory, holding the run's final model."""
    return sorted(p for p in (run_dir / "bands").iterdir() if p.is_dir())[-1]


def rms(x: torch.Tensor) -> float:
    return float(x.abs().square().mean().sqrt())


def test_start_row_residuals_match_a_helmholtz_solve(tiny_two_band_run):
    """A start row's u is the warm start: a Helmholtz solve on the band's starting
    model. Its data residual, wavefield error and PDE residual are recomputed."""
    run_dir = tiny_two_band_run.run_dir
    problem = build_problem(tiny_two_band_run.config)
    _, rows = read_tape(run_dir)
    bands = tiny_two_band_run.config.continuation.bands
    for b, c_start in enumerate(band_start_models(run_dir, problem)):
        model = VelocityModel.from_field(
            problem.grid,
            torch.as_tensor(c_start, dtype=problem.dtype),
        )
        band = problem.make_band(bands[b].frequencies_hz, model)
        wf = Wavefield(problem.grid, band.frequency_selection, velocity_model=model)
        op = dict(space_order=problem.space_order, damping_scale=problem.damping_scale)
        u = torch.stack(
            [s.amplitude for s in HelmholtzSolver(wf, band.geometry, **op).solve()]
        )
        u_star = torch.stack([s.amplitude for s in band.true_wavefields])
        d_obs = band.geometry.extract_observations(u_star)
        d_syn = band.geometry.extract_observations(u)
        q = torch.stack(
            [
                band.geometry.source_field(i).to(wf.cdtype)
                for i in range(band.geometry.n_shots)
            ]
        ) * (problem.grid.t0**2)
        r_pde = WaveEquation(wf, **op).residual(u, model.c, q)
        sl = (slice(None), slice(None)) + problem.grid.interior_slice

        start = band_rows(rows, b)[0]
        assert start["rel_data_residual"] == pytest.approx(
            float((d_syn - d_obs).norm() / d_obs.norm()), rel=1e-6
        )
        assert start["rel_data_residual"] > 0
        assert start["rel_wavefield_error"] == pytest.approx(
            float((u[sl] - u_star[sl]).norm() / u_star[sl].norm()), rel=1e-6
        )
        # PDE scale |lambda_tt| * u_ref, u_ref the interior RMS of the warm start;
        # the sum over interior + PML is normalised by the interior node count.
        lam_tt = band.frequency_selection.symbols_broadcast()[1].abs().real
        u_ref = u[sl].abs().square().mean(dim=(2, 3), keepdim=True).sqrt()
        n_int = u[sl][0, 0].numel()
        expected = float(
            (
                (r_pde / (lam_tt * u_ref)).abs().square().sum()
                / (n_int * u.shape[0] * u.shape[1])
            ).sqrt()
        )
        assert start["pde_rel_residual"] == pytest.approx(expected, rel=1e-4, abs=1e-12)


def test_model_errors_match_the_band_models(tiny_two_band_run):
    """Region RMSE / bias, ssim_brain and the c extremes, recomputed from each
    band's starting model and its saved final model."""
    run_dir = tiny_two_band_run.run_dir
    problem = build_problem(tiny_two_band_run.config)
    _, rows = read_tape(run_dir)
    starts = band_start_models(run_dir, problem)
    finals = starts[1:] + [saved_final_model(final_band_dir(run_dir), problem)]
    for b, (c_start, c_final) in enumerate(zip(starts, finals)):
        rows_b = band_rows(rows, b)
        for row, c in ((rows_b[0], c_start), (rows_b[-1], c_final)):
            for key, value in expected_model_error(problem, c).items():
                # Saved models are float32: ~1e-4 m/s against a 90 m/s range.
                assert row[key] == pytest.approx(value, rel=1e-5, abs=1e-5), (b, key)


def run_cli(tmp_path: Path, repo: Path, user: dict, expect: int = 0) -> Path:
    """Run ``user`` (a run config) through the CLI; return its run directory."""
    path = tmp_path / "run_config.yaml"
    path.write_text(yaml.safe_dump(user))
    run_dir = tmp_path / "run"
    argv = ["--config", str(path), "--out", str(run_dir)]
    assert main.main(argv, repo_root=repo) == expect
    return run_dir


def test_reg_term_and_model_update_at_each_row(tmp_path, git_repo):
    """reg_term is w_reg * R(c) at the logged model; rel_model_update compares
    with the previous row (here the start row: n_iter = 1)."""
    w_reg = 1e-3
    run_dir = run_cli(
        tmp_path,
        git_repo,
        deep_merge(
            TINY_RUN_CONFIG,
            {
                "loss": {
                    "weights": {"reg": w_reg},
                    "regulariser": {"name": "tikhonov"},
                },
                "optimiser": {"n_iter": 1},
            },
        ),
    )
    _, rows = read_tape(run_dir)
    assert [r["iter"] for r in rows] == [0, 1]
    problem = build_problem(resolve_config(TINY_RUN_CONFIG))
    sl = problem.grid.interior_slice
    c_start = problem.init_velocity.c[sl].double()
    c_final = torch.as_tensor(saved_final_model(final_band_dir(run_dir), problem))[
        sl
    ].double()
    reg = Regulariser(kind="tikhonov", eps=1e-4, grid=problem.grid)  # eps unused
    for row, c in zip(rows, (c_start, c_final)):
        # The saved c is float32: its cell-to-cell differences carry ~1e-4 error.
        assert row["reg_term"] == pytest.approx(w_reg * float(reg(c)), rel=1e-3)
        assert row["pde_term"] + row["data_term"] + row["reg_term"] == pytest.approx(
            row["loss_total"], rel=1e-10
        )
    assert rows[-1]["rel_model_update"] == pytest.approx(
        float((c_final - c_start).norm() / c_start.norm()), rel=1e-3
    )
    assert rows[-1]["rel_model_update"] > 0


def test_reg_term_is_zero_without_a_regulariser(tiny_two_band_run):
    _, rows = read_tape(tiny_two_band_run.run_dir)
    assert {r["reg_term"] for r in rows} == {0.0}
    for r in rows:
        assert r["pde_term"] + r["data_term"] == pytest.approx(
            r["loss_total"], rel=1e-10
        )


# --------------------------------------------------------------------------- #
# Nothing to score is a config error at startup
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "change",
    [
        # no truth with a brain region
        {"truth": {"profile": "overdensity", "extra": {"radius": 0.012}}},
        {"truth": {"profile": "homogeneous"}},
        # a 23-cell SSIM window (3 h) on a 20 x 20 interior
        {"metrics": {"ssim": {"sigma": 7.9e-3}}},
        # an 11-cell window (1.5 h) erodes the whole tiny brain region
        {"metrics": {"ssim": {"sigma": 3.95e-3}}},
        # a truth constant over the brain region has no SSIM data range
        {"truth": {"profile": "shepp_logan_skull"}},
    ],
)
def test_nothing_to_score_is_a_config_error(tmp_path, git_repo, capsys, change):
    run_dir = run_cli(tmp_path, git_repo, deep_merge(TINY_RUN_CONFIG, change), 2)
    assert "config error:" in capsys.readouterr().err
    assert not (run_dir / "tape.csv").exists()


def test_raw_k_run_logs_its_box_term_and_stays_reported_in_the_box(tmp_path, git_repo):
    """Under raw_k the logged terms, box term included, sum to the loss; the
    reported speed is inside the box."""
    run_dir = run_cli(
        tmp_path,
        git_repo,
        deep_merge(
            TINY_RUN_CONFIG,
            {"optimiser": {"n_iter": 3, "model_latent": "raw_k"}},
        ),
    )
    _, rows = read_tape(run_dir)
    grid = TINY_RUN_CONFIG["grid"]
    for r in rows:
        total = r["pde_term"] + r["data_term"] + r["reg_term"] + r["box_term"]
        assert total == pytest.approx(r["loss_total"], rel=1e-10)
        assert r["box_term"] >= 0
        assert grid["c_min"] <= r["c_min"] <= r["c_max"] <= grid["c_max"]
        assert 0 <= r["sat_frac"] <= 1
