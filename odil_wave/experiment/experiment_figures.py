"""Experiment figures: the completed runs of an experiment compared.

:func:`postprocess_experiment_figures` reads only an experiment directory
(``experiment.json`` and each completed run's directory) and writes PNGs at
:data:`~odil_wave.experiment.postprocess.DPI` into ``<experiment_dir>/figures/``,
with a CSV beside a figure for every derived number that is not on a tape. It
draws only with more than one completed run: a failed, interrupted or pending
run has no final model to compare. Launch post-processing calls it after
``summary.csv`` (``launch.postprocess_experiment_level``).

As with the per-run set (:mod:`~odil_wave.experiment.postprocess`), the set is
fixed in code, each figure a function ``(experiment, scales) -> Plot | None``,
and colour scales come from the truth alone, which every run of an experiment
shares. The set depends on where the swept keys go (:class:`SweepAxes`,
:func:`experiment_plots`): recovery first, then the metrics that rank the runs,
then convergence and profiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from matplotlib.figure import Figure

from .rundir import load_experiment_record
from .postprocess import (
    VELOCITY_CMAP,
    ColourScales,
    Plot,
    draw_map,
    tape_value,
    head_centre,
    save_plot,
)
from .saved import PathLike, ProblemArrays, SavedRun, band_label
from .spec import format_value


@dataclass
class ComparedRun:
    """A completed run of an experiment, as its ``experiment.json`` entry
    names it, with its saved run directory."""

    label: str
    values: Dict[str, Any]  # swept key -> its value in this run
    is_baseline: bool
    run: SavedRun

    @property
    def final(self) -> Dict[str, Any]:
        """The run's final tape row."""
        return self.run.tape[-1]

    @property
    def c(self) -> np.ndarray:
        """The run's final model (interior velocity)."""
        return self.run.bands[-1].c

    @property
    def title(self) -> str:
        return self.label + (" (baseline)" if self.is_baseline else "")


@dataclass(frozen=True)
class SweepAxes:
    """Where an experiment's swept keys go in its figures: ``x`` a numeric
    key along an x axis and the recovery grid's columns, ``group`` the other
    of two keys, the grid's rows and one line each. Both ``None`` for one
    categorical key, two categorical keys or more than two keys."""

    x: Optional[str] = None
    group: Optional[str] = None


@dataclass
class SavedExperiment:
    """A read-only view of an experiment directory: its record and its
    completed runs in the spec's order."""

    path: Path
    record: Dict[str, Any]
    runs: List[ComparedRun]

    @classmethod
    def load(cls, exp_dir: PathLike) -> "SavedExperiment":
        """Read the experiment directory ``exp_dir``; :class:`SchemaVersionError`
        if its ``experiment.json`` is of a format this code can't read."""
        path = Path(exp_dir)
        record = load_experiment_record(path / "experiment.json")
        runs = [
            ComparedRun(
                label=entry["label"],
                values=entry["values"],
                is_baseline=bool(entry["is_baseline"]),
                run=SavedRun.load(path / entry["dir"]),
            )
            for entry in record["runs"]
            if entry["status"] == "completed"
        ]
        return cls(path=path, record=record, runs=runs)

    @property
    def sweep_keys(self) -> List[str]:
        return self.record["sweep_keys"]

    @property
    def axes(self) -> SweepAxes:
        """The last numeric key of one or two swept keys is ``x``."""
        keys = self.sweep_keys
        numeric = [k for k in keys if _numeric(self.values_of(k))]
        if len(keys) > 2 or not numeric:
            return SweepAxes()
        x = numeric[-1]
        return SweepAxes(x=x, group=next((k for k in keys if k != x), None))

    def values_of(self, key: str) -> List[Any]:
        """The distinct values of swept ``key`` over the completed runs:
        ascending if numeric, else in the spec's order."""
        seen: List[Any] = []
        for r in self.runs:
            if r.values[key] not in seen:
                seen.append(r.values[key])
        return sorted(seen) if _numeric(seen) else seen

    def run_at(self, values: Dict[str, Any]) -> Optional[ComparedRun]:
        """The completed run with these swept ``values``, if any."""
        return next(
            (r for r in self.runs if all(r.values[k] == v for k, v in values.items())),
            None,
        )

    @property
    def problem(self) -> Optional[ProblemArrays]:
        """``problem.npz`` of the first run (every run shares the truth)."""
        return self.runs[0].run.problem


ExperimentPlotFn = Callable[[SavedExperiment, Optional[ColourScales]], Optional[Plot]]


@dataclass(frozen=True)
class Metric:
    """A tape column compared across runs, and how to read it."""

    column: str
    unit: str = ""
    higher_is_better: bool = False
    log: bool = False
    vs_start: bool = True  # the metrics table shows its change from the start row

    @property
    def title(self) -> str:
        return self.column + (f" [{self.unit}]" if self.unit else "")

    def format(self, v: Optional[float]) -> str:
        """A value as table text."""
        if v is None:
            return "–"
        if self.log:
            return f"{v:.1e}"
        if not self.unit:
            return f"{v:.3f}"
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"

    def change(self, v: Optional[float], start: Optional[float]) -> Tuple[str, float]:
        """The change of ``v`` from ``start`` as text (``×ratio`` when log,
        else ``+Δ (+%)``) and a score, positive when better and 0 without one."""
        if v is None or not start:
            return "–", 0.0
        sign = 1 if self.higher_is_better else -1
        if self.log:
            return f"×{v / start:.2g}", sign * float(np.log10(v / start))
        d = v - start
        return f"{d:+.3g} ({d / abs(start):+.0%})", sign * d / abs(start)


# The final metrics, in the order every figure shows them.
METRICS = [
    Metric("rmse_brain", "m/s"),
    Metric("ssim_brain", higher_is_better=True),
    Metric("rmse_skull", "m/s"),
    Metric("rel_data_residual", log=True),
    # Its start row follows the warm start's exact solve: a change from it says nothing.
    Metric("pde_rel_residual", log=True, vs_start=False),
    Metric("wall_s", "s", vs_start=False),
]
_BY_COLUMN = {m.column: m for m in METRICS}
CONVERGENCE_METRICS = [
    _BY_COLUMN[c]
    for c in ("rmse_brain", "rmse_skull", "rel_data_residual", "pde_rel_residual")
]


def _numeric(values: List[Any]) -> bool:
    """Whether the swept values are numbers (``bool`` and ``None`` are not)."""
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


def _log_scale(values: List[float]) -> Optional[str]:
    """``log`` when the nonzero values span a decade or more and all are
    positive, ``symlog`` when they span one with a ``0`` or a negative,
    else ``None``."""
    nonzero = [abs(v) for v in values if v != 0]
    if len(nonzero) < 2 or max(nonzero) < 10 * min(nonzero):
        return None
    return "log" if all(v > 0 for v in values) else "symlog"


def _linthresh(values: List[float]) -> float:
    """The smallest nonzero magnitude: a ``symlog`` scale is linear up to it,
    so a swept ``0`` shows."""
    return min(abs(v) for v in values if v != 0)


def _value_axis(ax, values: List[float]) -> None:
    """A log-like x axis over swept values (:func:`_log_scale`)."""
    scale = _log_scale(values)
    if scale == "log":
        ax.set_xscale("log")
    elif scale == "symlog":
        ax.set_xscale("symlog", linthresh=_linthresh(values))


def _value_norm(values: List[float]) -> Normalize:
    """A colour scale over swept values, log-like as :func:`_value_axis`."""
    lo, hi = min(values), max(values)
    scale = _log_scale(values)
    if scale == "log":
        return LogNorm(lo, hi)
    if scale == "symlog":
        return SymLogNorm(_linthresh(values), vmin=lo, vmax=hi)
    return Normalize(lo, hi)


def value_label(value: Any) -> str:
    """A swept value as figure text: a band list by its bands' kHz labels,
    a scalar as written in a run label."""
    if isinstance(value, list) and all(
        isinstance(b, dict) and "frequencies_hz" in b for b in value
    ):
        return "+".join(band_label(b["frequencies_hz"]) for b in value)
    return format_value(value)


# --------------------------------------------------------------------------- #
# Recovery
# --------------------------------------------------------------------------- #
def recovery(exp: SavedExperiment, scales: Optional[ColourScales]) -> Optional[Plot]:
    """The true model, then each run's final model, on the truth's velocity
    scale."""
    if exp.problem is None or scales is None:
        return None
    n = len(exp.runs) + 1
    fig = Figure(figsize=(4.2 * n + 1, 4.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    norm = scales.velocity_norm
    im = draw_map(axes[0], exp.runs[0].run, exp.problem.c_star, norm, VELOCITY_CMAP)
    axes[0].set_title("true model c*", fontweight="bold")
    for ax, r in zip(axes[1:], exp.runs):
        draw_map(ax, r.run, r.c, norm, VELOCITY_CMAP)
        ax.set_title(r.title)
        ax.set_ylabel("")
    fig.colorbar(im, ax=list(axes), shrink=0.8, label="c [m/s]")
    fig.suptitle("Recovery: final models against the true model")
    return Plot("recovery", fig)


def recovery_grid(
    exp: SavedExperiment, scales: Optional[ColourScales]
) -> Optional[Plot]:
    """Each run's final model on the truth's velocity scale, rows the group
    key's values and columns the x key's."""
    sweep = exp.axes
    if exp.problem is None or scales is None:
        return None
    rows, cols = exp.values_of(sweep.group), exp.values_of(sweep.x)
    size, gap = 2.0, 0.12  # panel side and gap between panels [in]
    left, right, bottom, top = 1.0, 1.2, 0.15, 1.1
    width = left + len(cols) * size + (len(cols) - 1) * gap + right
    height = bottom + len(rows) * size + (len(rows) - 1) * gap + top
    fig = Figure(figsize=(width, height))
    norm = scales.velocity_norm
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            x0 = left + j * (size + gap)
            y0 = height - top - (i + 1) * size - i * gap
            ax = fig.add_axes((x0 / width, y0 / height, size / width, size / height))
            r = exp.run_at({sweep.group: row, sweep.x: col})
            if r is not None:
                draw_map(ax, r.run, r.c, norm, VELOCITY_CMAP)
            else:
                ax.text(0.5, 0.5, "no completed run", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel(value_label(row) if j == 0 else "", fontweight="bold")
            if i == 0:
                ax.set_title(value_label(col), fontsize=10)
    grid_top = (height - top) / height
    grid_mid_y = (height - top - (len(rows) * (size + gap) - gap) / 2) / height
    grid_mid_x = (left + (len(cols) * (size + gap) - gap) / 2) / width
    fig.text(0.15 / width, grid_mid_y, sweep.group, rotation=90, va="center")
    fig.text(grid_mid_x, grid_top + 0.4 / height, sweep.x, ha="center")
    cax = fig.add_axes(
        (
            (width - right + 0.3) / width,
            grid_mid_y - 0.35 * len(rows) * size / height,
            0.18 / width,
            0.7 * len(rows) * size / height,
        )
    )
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=VELOCITY_CMAP), cax=cax, label="c [m/s]"
    )
    fig.suptitle("Recovery: final models", y=1 - 0.25 / height)
    return Plot("recovery_grid", fig)


# --------------------------------------------------------------------------- #
# Ranking the runs
# --------------------------------------------------------------------------- #
def metrics_table(
    exp: SavedExperiment, scales: Optional[ColourScales] = None
) -> Optional[Plot]:
    """A table of each run's final :data:`METRICS` and their change from the
    run's start row, coloured green better and red worse."""
    header = ["run"]
    for m in METRICS:
        header += [m.title, "vs start"] if m.vs_start else [m.title]
    text, colours = [], []
    cmap = colormaps["RdYlGn"]
    for r in exp.runs:
        row_text, row_colours = [r.title], ["white"]
        for m in METRICS:
            final = r.final[m.column]
            row_text.append(m.format(final))
            row_colours.append("white")
            if m.vs_start:
                change, score = m.change(final, r.run.tape[0][m.column])
                row_text.append(change)
                row_colours.append(
                    "white" if score == 0 else cmap(0.5 + 0.45 * np.tanh(2 * score))
                )
        text.append(row_text)
        colours.append(row_colours)
    fig = Figure(figsize=(19, 0.45 * len(text) + 1.0), layout="constrained")
    ax = fig.subplots()
    ax.axis("off")
    table = ax.table(
        cellText=text,
        colLabels=header,
        cellColours=colours,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    for (i, _), cell in table.get_celld().items():
        if i == 0:
            cell.set_text_props(fontweight="bold", fontsize=9)
            cell.set_facecolor("0.9")
    ax.set_title(
        "Final metrics; 'vs start' is the change from the run's start row "
        "(green better, red worse; × a ratio)",
        fontsize=11,
    )
    return Plot("metrics_table", fig)


def _spread(i: int, n: int) -> float:
    """The ``i``-th of ``n`` positions on a sequential colormap, its pale
    ends left out."""
    return 0.1 + 0.75 * i / max(n - 1, 1)


def metric_lines(
    exp: SavedExperiment, scales: Optional[ColourScales] = None
) -> Optional[Plot]:
    """Each final :data:`METRICS` against the x key, one line per value of
    the group key."""
    sweep = exp.axes
    xs = exp.values_of(sweep.x)
    groups = [None] if sweep.group is None else exp.values_of(sweep.group)
    cmap = colormaps["plasma"]
    fig = Figure(figsize=(16, 7.5), layout="constrained")
    axes = list(fig.subplots(2, 3).flat)
    for ax, m in zip(axes, METRICS):
        for i, group in enumerate(groups):
            at = {} if group is None else {sweep.group: group}
            ys = []
            for x in xs:
                r = exp.run_at({**at, sweep.x: x})
                ys.append(np.nan if r is None else tape_value(r.final[m.column], m.log))
            ax.plot(
                xs,
                ys,
                "o-",
                color="C0" if group is None else cmap(_spread(i, len(groups))),
                label="final" if group is None else value_label(group),
            )
        _value_axis(ax, xs)
        if m.log:
            ax.set_yscale("log")
        ax.set_title(f"{m.title}   ({'↑' if m.higher_is_better else '↓'} better)")
        ax.set_xlabel(sweep.x)
        ax.grid(alpha=0.3)
    if sweep.group is not None:
        axes[0].legend(title=sweep.group, fontsize="small")
    per = "" if sweep.group is None else f", one line per {sweep.group}"
    fig.suptitle(f"Final metrics against {sweep.x}{per}")
    return Plot("metric_lines", fig)


# --------------------------------------------------------------------------- #
# Convergence
# --------------------------------------------------------------------------- #
def _convergence_line(ax, r: ComparedRun, m: Metric, **style) -> None:
    ax.plot(
        [tape_value(row["n_evaluations"]) for row in r.run.tape],
        [tape_value(row[m.column], m.log) for row in r.run.tape],
        **style,
    )


def convergence_overlay(
    exp: SavedExperiment, scales: Optional[ColourScales] = None
) -> Optional[Plot]:
    """:data:`CONVERGENCE_METRICS` against ``n_evaluations`` (the fair cost
    axis), one line per run."""
    fig = Figure(figsize=(20, 4.5), layout="constrained")
    for ax, m in zip(fig.subplots(1, len(CONVERGENCE_METRICS)), CONVERGENCE_METRICS):
        for k, r in enumerate(exp.runs):
            _convergence_line(ax, r, m, marker=".", color=f"C{k % 10}", label=r.label)
        if m.log:
            ax.set_yscale("log")
        ax.set_title(m.column)
        ax.set_xlabel("n_evaluations")
        ax.grid(alpha=0.3)
        ax.legend(fontsize="small")
    fig.suptitle("Convergence against n_evaluations")
    return Plot("convergence_overlay", fig)


def convergence_faceted(
    exp: SavedExperiment, scales: Optional[ColourScales] = None
) -> Optional[Plot]:
    """:data:`CONVERGENCE_METRICS` against ``n_evaluations``, a row of panels
    per value of the group key and a line per value of the x key, coloured
    by it."""
    sweep = exp.axes
    rows, xs = exp.values_of(sweep.group), exp.values_of(sweep.x)
    norm, cmap = _value_norm(xs), colormaps["viridis"]
    fig = Figure(figsize=(17, 2.6 * len(rows) + 0.8), layout="constrained")
    axes = fig.subplots(len(rows), len(CONVERGENCE_METRICS), squeeze=False, sharex=True)
    for i, row in enumerate(rows):
        for j, m in enumerate(CONVERGENCE_METRICS):
            ax = axes[i, j]
            for x in xs:
                r = exp.run_at({sweep.group: row, sweep.x: x})
                if r is not None:
                    _convergence_line(
                        ax,
                        r,
                        m,
                        color=cmap(norm(x)),
                        linewidth=1.5,
                        label=value_label(x),
                    )
            if m.log:
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(m.column)
            if j == 0:
                ax.set_ylabel(value_label(row), fontweight="bold")
            if i == len(rows) - 1:
                ax.set_xlabel("n_evaluations")
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=axes.ravel().tolist(),
        shrink=0.6,
        label=sweep.x,
    )
    fig.suptitle(
        f"Convergence against n_evaluations, one row per {sweep.group}, "
        f"colour {sweep.x}"
    )
    return Plot("convergence_faceted", fig)


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def _profile_rows(r: ComparedRun, x, y, jc: int, c_star) -> List[Dict[str, Any]]:
    c = r.c[:, jc]
    return [
        {
            "label": r.label,
            "x_m": float(x[i]),
            "y_m": float(y[jc]),
            "c_star": float(c_star[i]),
            "c": float(c[i]),
        }
        for i in range(len(x))
    ]


def profile_overlay(
    exp: SavedExperiment, scales: Optional[ColourScales] = None
) -> Optional[Plot]:
    """Truth and each run's final ``c`` along the horizontal line through the
    head region's centre, the samples in ``profile_overlay.csv``."""
    if exp.problem is None:
        return None
    _, jc = head_centre(exp.problem)
    x, y = exp.runs[0].run.interior_axes
    c_star = exp.problem.c_star[:, jc]
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    ax.plot(x * 1e3, c_star, "k-", linewidth=2, label="c*")
    table: List[Dict[str, Any]] = []
    for k, r in enumerate(exp.runs):
        ax.plot(x * 1e3, r.c[:, jc], color=f"C{k % 10}", label=r.label)
        table += _profile_rows(r, x, y, jc, c_star)
    ax.set_title(
        f"Horizontal profile through the head centre (y = {y[jc] * 1e3:.1f} mm)"
    )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("c [m/s]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small")
    return Plot("profile_overlay", fig, table)


def profiles_faceted(
    exp: SavedExperiment, scales: Optional[ColourScales] = None
) -> Optional[Plot]:
    """Truth and each run's final ``c`` along the horizontal line through the
    head region's centre, a panel per value of the group key and a line per
    value of the x key, the samples in ``profiles_faceted.csv``."""
    sweep = exp.axes
    if exp.problem is None:
        return None
    rows, xs = exp.values_of(sweep.group), exp.values_of(sweep.x)
    norm, cmap = _value_norm(xs), colormaps["viridis"]
    _, jc = head_centre(exp.problem)
    x, y = exp.runs[0].run.interior_axes
    c_star = exp.problem.c_star[:, jc]
    fig = Figure(figsize=(14, 2.4 * len(rows) + 0.8), layout="constrained")
    axes = fig.subplots(len(rows), 1, squeeze=False, sharex=True)[:, 0]
    table: List[Dict[str, Any]] = []
    for ax, row in zip(axes, rows):
        ax.plot(x * 1e3, c_star, "k-", linewidth=2.2, label="c*")
        for value in xs:
            r = exp.run_at({sweep.group: row, sweep.x: value})
            if r is None:
                continue
            ax.plot(
                x * 1e3,
                r.c[:, jc],
                color=cmap(norm(value)),
                linewidth=1.1,
                label=value_label(value),
            )
            table += _profile_rows(r, x, y, jc, c_star)
        ax.set_ylabel(f"{value_label(row)}\nc [m/s]", fontweight="bold")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("x [mm]")
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=list(axes), shrink=0.6, label=sweep.x
    )
    fig.suptitle(
        f"Horizontal profile through the head centre (y = {y[jc] * 1e3:.1f} mm), "
        f"one panel per {sweep.group}, colour {sweep.x}"
    )
    return Plot("profiles_faceted", fig, table)


# The per-experiment set of each sweep shape, in drawing order: no x key, an
# x key alone, and an x key with a group key.
CATEGORICAL_PLOTS: List[ExperimentPlotFn] = [
    recovery,
    metrics_table,
    convergence_overlay,
    profile_overlay,
]
LINE_PLOTS: List[ExperimentPlotFn] = [
    recovery,
    metric_lines,
    convergence_overlay,
    profile_overlay,
]
GRID_PLOTS: List[ExperimentPlotFn] = [
    recovery_grid,
    metric_lines,
    convergence_faceted,
    profiles_faceted,
]


def experiment_plots(sweep: SweepAxes) -> List[ExperimentPlotFn]:
    """The figure set of an experiment whose swept keys go to ``sweep``."""
    if sweep.x is None:
        return CATEGORICAL_PLOTS
    return LINE_PLOTS if sweep.group is None else GRID_PLOTS


def postprocess_experiment_figures(exp_dir: PathLike) -> List[Path]:
    """Draw the experiment figure set of ``exp_dir`` into
    ``<exp_dir>/figures/``, only with more than one completed run. Returns the
    written paths."""
    exp = SavedExperiment.load(exp_dir)
    if len(exp.runs) < 2:
        return []
    scales = ColourScales.of_run(exp.runs[0].run)
    written: List[Path] = []
    for draw in experiment_plots(exp.axes):
        plot = draw(exp, scales)
        if plot is not None:
            written += save_plot(plot, exp.path / "figures")
    return written
