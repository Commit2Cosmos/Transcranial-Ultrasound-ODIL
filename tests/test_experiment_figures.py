"""Experiment figures: the runs of an experiment compared, drawn into the
experiment directory's ``figures/`` from what it holds, only with more than one
completed run. Which figures an experiment gets depends on its sweep: one
categorical key, one numeric key, or a key and a numeric key (a grid).

The experiment directories here are copies of the session's tiny two-band run,
each shifted so the runs differ, with a hand-written ``experiment.json``.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import main
from odil_wave.experiment import experiment_figures
from odil_wave.experiment.experiment_figures import SavedExperiment
from odil_wave.experiment.launch import postprocess_experiment
from odil_wave.experiment.postprocess import ColourScales
from odil_wave.experiment.saved import BandArrays
from odil_wave.experiment.tape import load_tape
from test_saved_run import band_dirs, load_npz
from test_tape import read_tape

DPI = 150

# One categorical swept key, or more keys none of which is numeric.
CATEGORICAL_OUTPUTS = {
    "recovery.png",
    "metrics_table.png",
    "convergence_overlay.png",
    "profile_overlay.png",
    "profile_overlay.csv",
}
# One numeric swept key.
NUMERIC_OUTPUTS = {
    "recovery.png",
    "metric_lines.png",
    "convergence_overlay.png",
    "profile_overlay.png",
    "profile_overlay.csv",
}
# A key and a numeric key.
GRID_OUTPUTS = {
    "recovery_grid.png",
    "metric_lines.png",
    "convergence_faceted.png",
    "profiles_faceted.png",
    "profiles_faceted.csv",
}

# Tape columns a run copy scales by (1 + shift) at every row but the first.
SHIFTED_COLUMNS = ["rmse_brain", "rmse_skull", "rel_data_residual", "wall_s"]


def shifted_copy(run_dir: Path, dest: Path, shift: float) -> None:
    """Copy ``run_dir`` to ``dest`` with its metrics after the start row scaled
    by ``1 + shift``, its evaluations by ``1 + 2·shift``, and every band's
    ``c`` raised by ``100·shift`` m/s."""
    shutil.copytree(run_dir, dest)
    shutil.rmtree(dest / "figures", ignore_errors=True)
    with open(dest / "tape.csv", newline="") as f:
        header = csv.DictReader(f).fieldnames
    rows = load_tape(dest)
    with open(dest / "tape.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for k, row in enumerate(rows):
            if k:
                for column in SHIFTED_COLUMNS:
                    row[column] *= 1 + shift
                row["n_evaluations"] = round(row["n_evaluations"] * (1 + 2 * shift))
            writer.writerow({c: "" if row[c] is None else row[c] for c in header})
    for band in band_dirs(dest):
        arrays = BandArrays.load(band / "arrays.npz")
        replace(arrays, c=arrays.c + 100 * shift).save(band / "arrays.npz")


REG = "loss.weights.reg"
BANDS = "continuation.bands"


def make_experiment(
    tmp_path: Path, source: Path, runs: list, keys: tuple = (REG,)
) -> Path:
    """An experiment directory of ``runs``: ``(label, value, status, shift)``,
    the first the baseline, ``value`` a tuple of one value per key with more
    than one key. A run that isn't ``completed`` has no directory."""
    exp = tmp_path / "experiment"
    entries = []
    for index, (label, value, status, shift) in enumerate(runs):
        name = f"{index:02d}_{label}"
        if status == "completed":
            shifted_copy(source, exp / "runs" / name, shift)
        entries.append(
            {
                "index": index,
                "label": label,
                "dir": f"runs/{name}",
                "values": dict(zip(keys, value if len(keys) > 1 else (value,))),
                "is_baseline": index == 0,
                "status": status,
            }
        )
    record = {
        "schema_version": 2,
        "id": "0001-reg",
        "sweep_keys": list(keys),
        "status": "completed",
        "runs": entries,
    }
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "experiment.json").write_text(json.dumps(record))
    return exp


NUMERIC = [
    ("reg-0", 0.0, "completed", 0.0),
    ("reg-1e-7", 1e-7, "completed", 0.5),
    ("reg-1e-6", 1e-6, "completed", 1.0),
]

TWO_BANDS = [{"frequencies_hz": [30e3]}, {"frequencies_hz": [40e3]}]
CATEGORICAL = [
    ("two-bands", TWO_BANDS, "completed", 0.0),
    ("one-band", TWO_BANDS[1:], "completed", 0.5),
]

# Rows the band lists in spec order, columns the weights ascending.
GRID = [
    ("two-bands_reg-1e-6", (TWO_BANDS, 1e-6), "completed", 0.0),
    ("two-bands_reg-0", (TWO_BANDS, 0.0), "completed", 0.3),
    ("one-band_reg-1e-6", (TWO_BANDS[1:], 1e-6), "completed", 0.6),
    ("one-band_reg-0", (TWO_BANDS[1:], 0.0), "completed", 1.0),
]
GRID_ROWS = ["30khz+40khz", "40khz"]
GRID_COLUMNS = ["0", "1e-6"]
# Run labels at (row, column), in reading order.
GRID_CELLS = [
    "two-bands_reg-0",
    "two-bands_reg-1e-6",
    "one-band_reg-0",
    "one-band_reg-1e-6",
]


@pytest.fixture
def numeric_experiment(tiny_two_band_run, tmp_path) -> Path:
    return make_experiment(tmp_path, tiny_two_band_run.run_dir, NUMERIC)


@pytest.fixture
def categorical_experiment(tiny_two_band_run, tmp_path) -> Path:
    return make_experiment(tmp_path, tiny_two_band_run.run_dir, CATEGORICAL, (BANDS,))


@pytest.fixture
def grid_experiment(tiny_two_band_run, tmp_path) -> Path:
    return make_experiment(tmp_path, tiny_two_band_run.run_dir, GRID, (BANDS, REG))


def outputs(exp: Path) -> set:
    figures = exp / "figures"
    return {p.name for p in figures.iterdir()} if figures.is_dir() else set()


@pytest.mark.parametrize(
    "fixture, expected",
    [
        ("categorical_experiment", CATEGORICAL_OUTPUTS),
        ("numeric_experiment", NUMERIC_OUTPUTS),
        ("grid_experiment", GRID_OUTPUTS),
    ],
)
def test_an_experiment_draws_the_figures_of_its_sweep(request, fixture, expected):
    exp = request.getfixturevalue(fixture)

    postprocess_experiment(exp)

    assert outputs(exp) == expected
    for png in (exp / "figures").glob("*.png"):
        with Image.open(png) as img:
            assert [round(d) for d in img.info["dpi"]] == [DPI, DPI], png.name


def test_two_categorical_keys_draw_the_categorical_figures(tiny_two_band_run, tmp_path):
    runs = [
        ("two-bands_a", (TWO_BANDS, "a"), "completed", 0.0),
        ("one-band_b", (TWO_BANDS[1:], "b"), "completed", 0.5),
    ]
    exp = make_experiment(
        tmp_path, tiny_two_band_run.run_dir, runs, (BANDS, "model.latent")
    )

    postprocess_experiment(exp)

    assert outputs(exp) == CATEGORICAL_OUTPUTS


def test_an_experiment_of_a_newer_schema_version_is_not_postprocessed(
    numeric_experiment, capsys
):
    path = numeric_experiment / "experiment.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema_version": 3}))

    assert main.main(["--postprocess", str(numeric_experiment)]) == 2

    assert "schema_version 3" in capsys.readouterr().err
    assert outputs(numeric_experiment) == set()


def test_a_version_1_experiment_is_postprocessed(numeric_experiment):
    """Version 1 records one ``sweep_key`` and a ``value`` per run."""
    path = numeric_experiment / "experiment.json"
    record = json.loads(path.read_text())
    record.update(schema_version=1, sweep_key=record.pop("sweep_keys")[0])
    for entry in record["runs"]:
        entry["value"] = entry.pop("values")[REG]
    path.write_text(json.dumps(record))

    assert main.main(["--postprocess", str(numeric_experiment)]) == 0

    assert outputs(numeric_experiment) == NUMERIC_OUTPUTS
    with open(numeric_experiment / "summary.csv", newline="") as f:
        assert next(csv.reader(f))[:3] == ["index", "label", REG]


def test_an_experiment_with_one_completed_run_draws_no_figures(
    tiny_two_band_run, tmp_path
):
    runs = [("reg-0", 0.0, "completed", 0.0), ("reg-1e-6", 1e-6, "failed", 0.0)]
    exp = make_experiment(tmp_path, tiny_two_band_run.run_dir, runs)

    postprocess_experiment(exp)

    assert outputs(exp) == set()
    assert (exp / "summary.csv").is_file()


# --------------------------------------------------------------------------- #
# The figures
# --------------------------------------------------------------------------- #
def run_dirs(exp: Path) -> dict:
    """Each run's directory by its label."""
    return {d.name.split("_", 1)[1]: d for d in sorted((exp / "runs").iterdir())}


def tape_rows(run_dir: Path) -> list:
    _, rows = read_tape(run_dir)
    return rows


def final_c(run_dir: Path) -> np.ndarray:
    return load_npz(band_dirs(run_dir)[-1] / "arrays.npz")["c"]


def labelled(ax, label: str):
    (line,) = [line for line in ax.get_lines() if line.get_label() == label]
    return line


def image_axes(fig) -> list:
    return [ax for ax in fig.axes if ax.get_images()]


def scales_of(exp: SavedExperiment) -> ColourScales:
    return ColourScales.of_run(exp.runs[0].run)


def test_recovery_is_the_true_model_then_each_final_model(categorical_experiment):
    exp = SavedExperiment.load(categorical_experiment)
    dirs = run_dirs(categorical_experiment)
    c_star = load_npz(dirs["two-bands"] / "problem.npz")["c_star"]
    norm = scales_of(exp).velocity_norm

    fig = experiment_figures.recovery(exp, scales_of(exp)).figure

    axes = image_axes(fig)
    assert [ax.get_title() for ax in axes] == [
        "true model c*",
        "two-bands (baseline)",
        "one-band",
    ]
    fields = [c_star, final_c(dirs["two-bands"]), final_c(dirs["one-band"])]
    for ax, field in zip(axes, fields):
        image = ax.get_images()[0]
        np.testing.assert_array_equal(np.asarray(image.get_array()).T, field)
        assert image.get_clim() == (norm.vmin, norm.vmax)


def test_recovery_grid_is_each_final_model_at_its_swept_values(grid_experiment):
    exp = SavedExperiment.load(grid_experiment)
    dirs = run_dirs(grid_experiment)

    fig = experiment_figures.recovery_grid(exp, scales_of(exp)).figure

    axes = image_axes(fig)
    for ax, label in zip(axes, GRID_CELLS):
        image = ax.get_images()[0]
        np.testing.assert_array_equal(
            np.asarray(image.get_array()).T, final_c(dirs[label])
        )
    assert [ax.get_title() for ax in axes[:2]] == GRID_COLUMNS
    assert [axes[0].get_ylabel(), axes[2].get_ylabel()] == GRID_ROWS
    assert {BANDS, REG} <= {t.get_text() for t in fig.texts}


def test_a_grid_cell_without_a_completed_run_is_empty(tiny_two_band_run, tmp_path):
    runs = GRID[:3] + [(*GRID[3][:2], "failed", 0.0)]
    exp = SavedExperiment.load(
        make_experiment(tmp_path, tiny_two_band_run.run_dir, runs, (BANDS, REG))
    )

    fig = experiment_figures.recovery_grid(exp, scales_of(exp)).figure

    panels = fig.axes[:4]  # in reading order, before the colourbar
    assert [bool(ax.get_images()) for ax in panels] == [True, True, False, True]
    assert panels[2].get_ylabel() == GRID_ROWS[1]


METRIC_TITLES = [
    "rmse_brain [m/s]",
    "ssim_brain",
    "rmse_skull [m/s]",
    "rel_data_residual",
    "pde_rel_residual",
    "wall_s [s]",
]


def test_metrics_table_is_each_runs_final_and_change_from_its_start(
    categorical_experiment,
):
    exp = SavedExperiment.load(categorical_experiment)
    dirs = run_dirs(categorical_experiment)

    ax = experiment_figures.metrics_table(exp).figure.axes[0]

    cells = ax.tables[0].get_celld()
    n_cols = max(j for _, j in cells) + 1
    text = [
        [cells[i, j].get_text().get_text() for j in range(n_cols)] for i in range(3)
    ]
    # No change from the start row for pde_rel_residual or wall_s.
    assert text[0] == [
        "run",
        "rmse_brain [m/s]",
        "vs start",
        "ssim_brain",
        "vs start",
        "rmse_skull [m/s]",
        "vs start",
        "rel_data_residual",
        "vs start",
        "pde_rel_residual",
        "wall_s [s]",
    ]
    assert [row[0] for row in text[1:]] == ["two-bands (baseline)", "one-band"]
    for i, label in enumerate(["two-bands", "one-band"], start=1):
        rows = tape_rows(dirs[label])
        start, final = rows[0], rows[-1]
        d = final["rmse_brain"] - start["rmse_brain"]
        assert text[i][2] == f"{d:+.3g} ({d / start['rmse_brain']:+.0%})"
        ratio = final["rel_data_residual"] / start["rel_data_residual"]
        assert text[i][8] == f"×{ratio:.2g}"
        red, green, _, _ = cells[i, 2].get_facecolor()
        assert (green > red) == (d < 0), "green where rmse_brain fell"


def test_metric_lines_are_the_final_metrics_against_a_numeric_key(
    numeric_experiment,
):
    exp = SavedExperiment.load(numeric_experiment)
    finals = [tape_rows(d)[-1] for d in run_dirs(numeric_experiment).values()]

    fig = experiment_figures.metric_lines(exp).figure

    assert [ax.get_title() for ax in fig.axes] == [
        f"{t}   ({'↑' if t == 'ssim_brain' else '↓'} better)" for t in METRIC_TITLES
    ]
    for ax, title in zip(fig.axes, METRIC_TITLES):
        column = title.split()[0]
        assert ax.get_xlabel() == REG
        (line,) = ax.get_lines()
        np.testing.assert_array_equal(line.get_xdata(), [0.0, 1e-7, 1e-6])
        np.testing.assert_array_equal(line.get_ydata(), [r[column] for r in finals])
        # 0 and a decade of positive weights: a symmetric log axis.
        assert ax.get_xscale() == "symlog"


def test_metric_lines_of_a_grid_are_one_line_per_row(grid_experiment):
    exp = SavedExperiment.load(grid_experiment)
    dirs = run_dirs(grid_experiment)

    ax = experiment_figures.metric_lines(exp).figure.axes[0]

    assert [t.get_text() for t in ax.get_legend().get_texts()] == GRID_ROWS
    for row, labels in zip(GRID_ROWS, [GRID_CELLS[:2], GRID_CELLS[2:]]):
        line = labelled(ax, row)
        np.testing.assert_array_equal(line.get_xdata(), [0.0, 1e-6])
        np.testing.assert_array_equal(
            line.get_ydata(), [tape_rows(dirs[k])[-1]["rmse_brain"] for k in labels]
        )


CONVERGENCE_COLUMNS = [
    "rmse_brain",
    "rmse_skull",
    "rel_data_residual",
    "pde_rel_residual",
]


def assert_convergence_line(line, rows: list, column: str) -> None:
    np.testing.assert_array_equal(line.get_xdata(), [r["n_evaluations"] for r in rows])
    ys = [np.nan if r[column] is None else r[column] for r in rows]
    np.testing.assert_array_equal(line.get_ydata(), ys)


def test_convergence_overlay_is_one_line_per_run_against_n_evaluations(
    numeric_experiment,
):
    exp = SavedExperiment.load(numeric_experiment)
    dirs = run_dirs(numeric_experiment)

    fig = experiment_figures.convergence_overlay(exp).figure

    assert [ax.get_title() for ax in fig.axes] == CONVERGENCE_COLUMNS
    for ax, column in zip(fig.axes, CONVERGENCE_COLUMNS):
        assert ax.get_xlabel() == "n_evaluations"
        for label, run_dir in dirs.items():
            assert_convergence_line(labelled(ax, label), tape_rows(run_dir), column)
    assert [ax.get_yscale() for ax in fig.axes] == ["linear", "linear", "log", "log"]


def test_convergence_faceted_is_a_row_per_group_and_a_line_per_value(
    grid_experiment,
):
    exp = SavedExperiment.load(grid_experiment)
    dirs = run_dirs(grid_experiment)

    fig = experiment_figures.convergence_faceted(exp).figure

    panels = np.array(fig.axes[:8]).reshape(2, 4)
    assert [ax.get_title() for ax in panels[0]] == CONVERGENCE_COLUMNS
    assert [ax.get_ylabel() for ax in panels[:, 0]] == GRID_ROWS
    for i in range(2):
        for ax, column in zip(panels[i], CONVERGENCE_COLUMNS):
            for value, label in zip(GRID_COLUMNS, GRID_CELLS[2 * i : 2 * i + 2]):
                rows = tape_rows(dirs[label])
                assert_convergence_line(labelled(ax, value), rows, column)


def head_row(problem) -> int:
    head = problem["brain_mask"] | problem["skull_mask"]
    return int(round(np.nonzero(head)[1].mean()))  # the head centroid's row


X_NODES = np.linspace(0.0, 0.05, 20)  # the tiny interior's nodes


def assert_profile(ax, table: list, label: str, line_label: str, c_star, c) -> None:
    np.testing.assert_array_equal(labelled(ax, line_label).get_ydata(), c)
    rows = [r for r in table if r["label"] == label]
    np.testing.assert_allclose([r["x_m"] for r in rows], X_NODES)
    np.testing.assert_array_equal([r["c"] for r in rows], c)
    np.testing.assert_array_equal([r["c_star"] for r in rows], c_star)


def test_profile_overlay_is_truth_and_each_runs_horizontal_profile(
    numeric_experiment,
):
    exp = SavedExperiment.load(numeric_experiment)
    dirs = run_dirs(numeric_experiment)
    problem = load_npz(dirs["reg-0"] / "problem.npz")
    jc = head_row(problem)
    c_star = problem["c_star"][:, jc]

    plot = experiment_figures.profile_overlay(exp)

    ax = plot.figure.axes[0]
    np.testing.assert_array_equal(labelled(ax, "c*").get_ydata(), c_star)
    for label, run_dir in dirs.items():
        assert_profile(ax, plot.table, label, label, c_star, final_c(run_dir)[:, jc])


def test_profiles_faceted_is_a_panel_per_group_and_a_line_per_value(
    grid_experiment,
):
    exp = SavedExperiment.load(grid_experiment)
    dirs = run_dirs(grid_experiment)
    problem = load_npz(dirs[GRID_CELLS[0]] / "problem.npz")
    jc = head_row(problem)
    c_star = problem["c_star"][:, jc]

    plot = experiment_figures.profiles_faceted(exp)

    panels = plot.figure.axes[:2]
    for i, ax in enumerate(panels):
        assert ax.get_ylabel().startswith(GRID_ROWS[i])
        np.testing.assert_array_equal(labelled(ax, "c*").get_ydata(), c_star)
        for value, label in zip(GRID_COLUMNS, GRID_CELLS[2 * i : 2 * i + 2]):
            c = final_c(dirs[label])[:, jc]
            assert_profile(ax, plot.table, label, value, c_star, c)
