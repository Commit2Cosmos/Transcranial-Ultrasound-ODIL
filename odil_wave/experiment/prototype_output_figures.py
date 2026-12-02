"""PROTOTYPE, throwaway: candidate experiment figures for the output redesign (v2).

Answers "what should the user see first to judge an experiment's result?"
Reads existing experiment directories, writes PNGs into
``outputs/prototypes/v2/<experiment id>/``. Not wired into anything.

    uv run python -m odil_wave.experiment.prototype_output_figures
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from .experiment_figures import ComparedRun, SavedExperiment
from .postprocess import VELOCITY_CMAP, ColourScales, draw_map, head_centre, tape_value
from .saved import band_label

OUT = Path("outputs/prototypes/v2")
EXPERIMENTS = [
    Path("outputs/experiments/0001-default-data-weight"),
    Path("outputs/experiments/0002-wavefield-preconditioner"),
]

# column, unit, higher_is_better, log
METRICS = [
    ("rmse_brain", "m/s", False, False),
    ("rmse_skull", "m/s", False, False),
    ("ssim_brain", "", True, False),
    ("rel_data_residual", "", False, True),
    ("pde_rel_residual", "", False, True),
    ("wall_s", "s", False, False),
]
CONVERGENCE = [
    ("rmse_brain", False),
    ("rmse_skull", False),
    ("rel_data_residual", True),
    ("pde_rel_residual", True),
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def value_label(key: str, v: Any) -> str:
    if key == "continuation.bands":
        return "+".join(band_label(b["frequencies_hz"]) for b in v)
    return str(v)


def axis_values(exp: SavedExperiment, key: str) -> List[Any]:
    """Distinct values of ``key``: sorted if numeric, else spec order."""
    seen: List[Any] = []
    for r in exp.runs:
        if r.values[key] not in seen:
            seen.append(r.values[key])
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in seen):
        seen.sort()
    return seen


def cell(exp: SavedExperiment, k0: str, v0: Any, k1: str, v1: Any) -> ComparedRun:
    return next(r for r in exp.runs if r.values[k0] == v0 and r.values[k1] == v1)


def short(key: str) -> str:
    return key.split(".")[-1]


def save(fig: Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=110)
    print(f"  {out / name}.png")


def fmt(v: float, col: str) -> str:
    if col.endswith("residual"):
        return f"{v:.1e}"
    if col == "ssim_brain":
        return f"{v:.3f}"
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"


def bare_map(ax, run, field, scales):
    im = draw_map(ax, run, field, scales.velocity_norm, VELOCITY_CMAP)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    return im


# --------------------------------------------------------------------------- #
# Recovery
# --------------------------------------------------------------------------- #
def recovery_strip(exp: SavedExperiment, scales: ColourScales):
    """1-axis: truth | each run's final model."""
    runs = exp.runs
    n = len(runs) + 1
    fig = Figure(figsize=(4.2 * n + 1, 4.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n))
    im = draw_map(
        axes[0], runs[0].run, exp.problem.c_star, scales.velocity_norm, VELOCITY_CMAP
    )
    axes[0].set_title("true model c*", fontweight="bold")
    for ax, r in zip(axes[1:], runs):
        draw_map(ax, r.run, r.c, scales.velocity_norm, VELOCITY_CMAP)
        ax.set_title(r.label + (" (baseline)" if r.is_baseline else ""))
        ax.set_ylabel("")
    fig.colorbar(im, ax=list(axes), shrink=0.8, label="c [m/s]")
    fig.suptitle("Recovery: final models vs true model")
    return fig


def recovery_grid(exp: SavedExperiment, scales: ColourScales):
    """2-axis: rows = first key, cols = second key, equal gaps both ways."""
    k0, k1 = exp.sweep_keys
    v0s, v1s = axis_values(exp, k0), axis_values(exp, k1)
    nr, nc = len(v0s), len(v1s)
    s, g = 2.0, 0.12  # panel size, gap [in]
    left, right, bottom, top = 0.7, 1.2, 0.15, 0.85
    W = left + nc * s + (nc - 1) * g + right
    H = bottom + nr * s + (nr - 1) * g + top
    fig = Figure(figsize=(W, H))
    for i, v0 in enumerate(v0s):
        for j, v1 in enumerate(v1s):
            x0 = left + j * (s + g)
            y0 = H - top - (i + 1) * s - i * g
            ax = fig.add_axes((x0 / W, y0 / H, s / W, s / H))
            r = cell(exp, k0, v0, k1, v1)
            im = bare_map(ax, r.run, r.c, scales)
            if i == 0:
                ax.set_title(value_label(k1, v1), fontsize=10)
            if j == 0:
                ax.set_ylabel(value_label(k0, v0), fontsize=10, fontweight="bold")
    cax = fig.add_axes(
        (
            (W - right + 0.3) / W,
            (H - top - nr * s) / H * 1.0 + 0.1,
            0.18 / W,
            0.7 * (nr * s) / H,
        )
    )
    fig.colorbar(im, cax=cax, label="c [m/s]")
    fig.suptitle(
        f"Recovery: final models — rows {short(k0)}, columns {short(k1)}",
        y=1 - 0.25 / H,
    )
    return fig


# --------------------------------------------------------------------------- #
# Metrics table (categorical sweeps): final value and change vs start row
# --------------------------------------------------------------------------- #
def table_rows(
    exp: SavedExperiment,
) -> Tuple[List[str], List[List[str]], List[List[float]]]:
    header = ["run"]
    for col, unit, *_ in METRICS:
        header.append(f"{col}" + (f" [{unit}]" if unit else ""))
        if col != "wall_s":
            header.append("vs start")
    text, score = [], []
    for r in exp.runs:
        row_t = [r.label + (" (baseline)" if r.is_baseline else "")]
        row_s = [0.0]
        for col, _, hib, log in METRICS:
            v = r.final[col]
            row_t.append(fmt(v, col))
            row_s.append(0.0)
            if col == "wall_s":
                continue
            s0 = r.run.tape[0][col]
            sign = 1 if hib else -1
            if s0 is None or v is None or s0 == 0:
                row_t.append("–")
                row_s.append(0.0)
            elif log:
                ratio = v / s0
                row_t.append(f"×{ratio:.2g}")
                row_s.append(sign * np.log10(ratio))
            else:
                d = v - s0
                rel = d / abs(s0)
                row_t.append(f"{d:+.3g} ({rel:+.0%})")
                row_s.append(sign * rel)
        text.append(row_t)
        score.append(row_s)
    return header, text, score


def metrics_table(exp: SavedExperiment):
    header, text, score = table_rows(exp)
    fig = Figure(figsize=(19, 0.45 * len(text) + 1.0), layout="constrained")
    ax = fig.subplots()
    ax.axis("off")
    cmap = colormaps["RdYlGn"]
    colours = [
        ["white" if s == 0 else cmap(0.5 + 0.45 * np.tanh(2 * s)) for s in row]
        for row in score
    ]
    t = ax.table(
        cellText=text,
        colLabels=header,
        cellColours=colours,
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.7)
    for (i, _), c in t.get_celld().items():
        if i == 0:
            c.set_text_props(fontweight="bold", fontsize=9)
            c.set_facecolor("0.9")
    ax.set_title(
        "Final metrics; 'vs start' = change from the run's start row "
        "(green better, red worse; × = ratio)",
        fontsize=11,
    )
    return fig


# --------------------------------------------------------------------------- #
# 2-axis: metric vs numeric key, one line per other key
# --------------------------------------------------------------------------- #
def metric_lines(exp: SavedExperiment):
    k0, k1 = exp.sweep_keys  # k0 = lines, k1 = x (numeric)
    v0s, v1s = axis_values(exp, k0), axis_values(exp, k1)
    cmap = colormaps["plasma"]
    fig = Figure(figsize=(16, 7.5), layout="constrained")
    axes = list(fig.subplots(2, 3).flat)
    for ax, (col, unit, hib, log) in zip(axes, METRICS):
        for i, v0 in enumerate(v0s):
            colour = cmap(0.1 + 0.75 * i / max(1, len(v0s) - 1))
            rs = [cell(exp, k0, v0, k1, v1) for v1 in v1s]
            ax.plot(
                v1s,
                [tape_value(r.final[col], log) for r in rs],
                "o-",
                color=colour,
                label=value_label(k0, v0),
            )
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
        arrow = "↑ better" if hib else "↓ better"
        ax.set_title(f"{col}{f' [{unit}]' if unit else ''}   ({arrow})")
        ax.set_xlabel(short(k1))
        ax.grid(alpha=0.3)
    axes[0].legend(title=short(k0), fontsize="small")
    fig.suptitle(f"Final metrics vs {short(k1)}, one line per {short(k0)}")
    return fig


def convergence_faceted(exp: SavedExperiment):
    """One row per k0 value, metric columns; lines coloured by k1 (sequential)."""
    k0, k1 = exp.sweep_keys
    v0s, v1s = axis_values(exp, k0), axis_values(exp, k1)
    cmap = colormaps["viridis"]
    norm = LogNorm(min(v1s), max(v1s))
    fig = Figure(figsize=(17, 2.6 * len(v0s) + 0.8), layout="constrained")
    axes = fig.subplots(len(v0s), len(CONVERGENCE), squeeze=False, sharex=True)
    for i, v0 in enumerate(v0s):
        for j, (col, log) in enumerate(CONVERGENCE):
            ax = axes[i, j]
            for v1 in v1s:
                r = cell(exp, k0, v0, k1, v1)
                ax.plot(
                    [row["n_evaluations"] for row in r.run.tape],
                    [tape_value(row[col], log) for row in r.run.tape],
                    color=cmap(norm(v1)),
                    linewidth=1.5,
                )
            if log:
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(col)
            if j == 0:
                ax.set_ylabel(value_label(k0, v0), fontweight="bold")
            if i == len(v0s) - 1:
                ax.set_xlabel("n_evaluations")
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=axes.ravel().tolist(),
        shrink=0.6,
        label=short(k1),
    )
    fig.suptitle(f"Convergence, one row per {short(k0)}, colour = {short(k1)}")
    return fig


def profiles_faceted(exp: SavedExperiment):
    k0, k1 = exp.sweep_keys
    v0s, v1s = axis_values(exp, k0), axis_values(exp, k1)
    cmap = colormaps["viridis"]
    norm = LogNorm(min(v1s), max(v1s))
    _, jc = head_centre(exp.problem)
    x, y = exp.runs[0].run.interior_axes
    fig = Figure(figsize=(14, 2.4 * len(v0s) + 0.8), layout="constrained")
    axes = fig.subplots(len(v0s), 1, squeeze=False, sharex=True)[:, 0]
    for ax, v0 in zip(axes, v0s):
        ax.plot(x * 1e3, exp.problem.c_star[:, jc], "k-", linewidth=2.2, label="c*")
        for v1 in v1s:
            r = cell(exp, k0, v0, k1, v1)
            ax.plot(x * 1e3, r.c[:, jc], color=cmap(norm(v1)), linewidth=1.1)
        ax.set_ylabel(f"{value_label(k0, v0)}\nc [m/s]", fontweight="bold")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("x [mm]")
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=list(axes), shrink=0.6, label=short(k1)
    )
    fig.suptitle(
        f"Horizontal profile through head centre (y = {y[jc] * 1e3:.0f} mm), "
        f"one row per {short(k0)}, colour = {short(k1)}"
    )
    return fig


# --------------------------------------------------------------------------- #
def main(paths: List[Path]) -> None:
    for path in paths:
        exp = SavedExperiment.load(path)
        scales = ColourScales.of_run(exp.runs[0].run)
        out = OUT / exp.record["id"]
        print(exp.record["id"])
        if len(exp.sweep_keys) == 1:
            save(recovery_strip(exp, scales), out, "A_recovery")
            save(metrics_table(exp), out, "B_metrics_table")
        else:
            save(recovery_grid(exp, scales), out, "A_recovery_grid")
            save(metric_lines(exp), out, "B_metric_lines")
            save(convergence_faceted(exp), out, "C_convergence_faceted")
            save(profiles_faceted(exp), out, "D_profiles_faceted")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]] or EXPERIMENTS)
