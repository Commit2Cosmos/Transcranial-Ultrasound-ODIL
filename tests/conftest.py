"""Shared fixtures for the odil_wave test-suite."""

import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import matplotlib

import pytest
import torch
import yaml

from odil_wave import (
    AcquisitionGeometry,
    Band,
    FrequencySelection,
    Grid,
    HelmholtzSolver,
    SourceSignal,
    VelocityModel,
    WaveEquation,
    Wavefield,
)
from odil_wave.experiment import deep_merge, resolve_config

matplotlib.use("Agg")

# The repo-root ``main.py`` CLI, importable as ``main``.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Small, shared problem parameters.
INTERIOR = (20, 24)  # non-square, so an x/y swap changes results
EXTENT = ((0.0, 0.05), (0.0, 0.05))
C_MIN, C_MAX = 1400.0, 1700.0
T_MAX, INIT_NT = 6e-5, 120
PML = 12
F0 = 40e3
N_CYCLES = 2.0
T_START = 5e-6
DTYPE = torch.float64


def make_grid(**overrides) -> Grid:
    """Build a tiny float64 grid; keyword overrides win over the defaults."""
    kw = dict(
        interior_shape=INTERIOR,
        interior_extent=EXTENT,
        c_min=C_MIN,
        c_max=C_MAX,
        pml_width=PML,
        pml_power=3,
        pml_R0=1e-6,
        t_max=T_MAX,
        init_nt=INIT_NT,
        cfl_safety=0.9,
        device=torch.device("cpu"),
        dtype=DTYPE,
    )
    kw.update(overrides)
    return Grid(**kw)


def make_source(grid, **overrides) -> SourceSignal:
    """Tone-burst wavelet at F0 on ``grid``; keyword overrides win."""
    kw = dict(
        kind="tone_burst",
        f0=F0,
        amplitude=1.0,
        n_cycles=N_CYCLES,
        envelope="gaussian",
        t_start=T_START,
    )
    kw.update(overrides)
    return SourceSignal(grid, **kw)


def make_geometry(grid, source, freq, **overrides) -> AcquisitionGeometry:
    """8-transducer point-injection ring; keyword overrides win."""
    kw = dict(
        n_transducers=8,
        sigma_s=4e-3,
        a_frac=0.55,
        b_frac=0.70,
        ring_center=None,
        source_spatial="point",
    )
    kw.update(overrides)
    return AcquisitionGeometry(grid, source, freq, **kw)


def make_model(grid, profile="homogeneous", **overrides) -> VelocityModel:
    """A velocity model on ``grid`` (1500 m/s background); overrides win."""
    kw = dict(base=1500.0, contrast=0.0)
    kw.update(overrides)
    return VelocityModel(grid, profile=profile, **kw)


def make_band(
    geometry, initial_model, observed, space_order=2, keep_factors=True
) -> Band:
    """A band on ``geometry`` from ``initial_model``, observing the per-shot
    ``observed`` wavefields at the receivers (``damping_scale`` 1)."""
    traces = geometry.extract_observations(torch.stack([w.amplitude for w in observed]))
    return Band(
        geometry,
        initial_model,
        traces,
        space_order=space_order,
        damping_scale=1.0,
        keep_factors=keep_factors,
        true_wavefields=observed,
    )


def rel_interior_error(x, ref, grid) -> float:
    """Relative L2 of ``x - ref`` over the interior (the last two axes are the
    full grid)."""
    sl = (...,) + grid.interior_slice
    return float(
        torch.linalg.vector_norm(x[sl] - ref[sl]) / torch.linalg.vector_norm(ref[sl])
    )


# Run config for a tiny single-band joint inversion: names only the values
# that differ from the default config. Shared with the run comparison.
TINY_RUN_CONFIG = yaml.safe_load((REPO_ROOT / "configs/checks/tiny.yaml").read_text())


def git(repo: Path, *args: str) -> str:
    """Run ``git -C repo <args>`` and return its trimmed stdout."""
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def make_git_repo(path: Path) -> Path:
    """A throwaway git repo at ``path`` with one commit: a ``uv.lock`` and a
    ``.gitignore`` that ignores ``outputs/``, as in the real repo."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q")
    (path / ".gitignore").write_text("outputs/\n")
    (path / "uv.lock").write_text("# a stand-in lockfile\n")
    (path / "tracked.txt").write_text("committed\n")
    commit_all(path, "init")
    return path


def commit_all(repo: Path, message: str) -> str:
    """Commit everything in ``repo``'s tree; return the new HEAD."""
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        message,
    )
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def git_repo(tmp_path) -> Path:
    """A clean throwaway git repo standing in for the code's repository."""
    return make_git_repo(tmp_path / "repo")


# ``uv`` stand-in: records its argv in $UV_LOG, then runs ``python <rest>``
# like ``uv run``.
STUB_UV = textwrap.dedent(
    f"""\
    #!{sys.executable}
    import json, os, sys

    args = sys.argv[1:]
    with open(os.environ["UV_LOG"], "w") as f:
        json.dump(args, f)
    assert args[:3] == ["run", "--frozen", "python"], args
    os.execv(sys.executable, [sys.executable, *args[3:]])
    """
)


@pytest.fixture
def stub_uv(tmp_path, monkeypatch) -> Path:
    """A stub ``uv`` first on ``PATH``, running this interpreter; returns the
    file its last argv is written to."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(STUB_UV)
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("UV_LOG", str(tmp_path / "uv.json"))
    return tmp_path / "uv.json"


@pytest.fixture
def new_run(tmp_path, git_repo):
    """``new_run(name)`` -> a fresh :class:`RunDirectory` at ``tmp_path/name``,
    for calling ``run_inverse`` directly."""
    from odil_wave.experiment import new_run_directory

    return lambda name="run": new_run_directory(out=tmp_path / name, repo_root=git_repo)


@pytest.fixture
def tiny_run_config() -> dict:
    """The tiny run config. Tests needing a variant ``deep_merge`` their changes
    onto it."""
    return deep_merge(TINY_RUN_CONFIG, {})


# Two bands of 3 outer steps each.
TINY_TWO_BAND_RUN = {
    "continuation": {"bands": [{"frequencies_hz": [30e3]}, {"frequencies_hz": [40e3]}]},
    "optimiser": {"n_iter": 3},
}


@pytest.fixture(scope="session")
def tiny_two_band_run(tmp_path_factory) -> SimpleNamespace:
    """One tiny two-band run through the CLI, shared by tests that only read it.

    Returns ``run_dir`` and the resolved ``config``.
    """
    import main

    root = tmp_path_factory.mktemp("tiny_two_band_run")
    user = deep_merge(TINY_RUN_CONFIG, TINY_TWO_BAND_RUN)
    config_path = root / "run_config.yaml"
    config_path.write_text(yaml.safe_dump(user))
    run_dir = root / "two_band"
    argv = ["--config", str(config_path), "--out", str(run_dir)]
    assert main.main(argv, repo_root=make_git_repo(root / "repo")) == 0
    return SimpleNamespace(run_dir=run_dir, config=resolve_config(user))


@pytest.fixture
def grid() -> Grid:
    """A fresh tiny grid for a single test."""
    return make_grid()


@pytest.fixture
def freq_selection(grid) -> FrequencySelection:
    """Single-frequency selection at F0 on the tiny grid."""
    return FrequencySelection.from_frequencies(grid, [F0])


@pytest.fixture
def source(grid) -> SourceSignal:
    """Tone-burst wavelet at F0."""
    return make_source(grid)


@pytest.fixture
def geometry(grid, source, freq_selection) -> AcquisitionGeometry:
    """8-transducer point-injection ring."""
    return make_geometry(grid, source, freq_selection)


@pytest.fixture
def homogeneous_model(grid) -> VelocityModel:
    """Uniform 1500 m/s medium on the tiny grid."""
    return make_model(grid)


@pytest.fixture(scope="module")
def wave_stack() -> SimpleNamespace:
    """A fully-solved frequency-domain forward problem, shared per test module."""
    g = make_grid()
    fs = FrequencySelection.from_frequencies(g, [F0])
    src = make_source(g)
    geom = make_geometry(g, src, fs)
    model = make_model(g)
    wf = Wavefield(g, fs, velocity_model=model)
    solver = HelmholtzSolver(wf, geom, space_order=2, damping_scale=1.0)
    sols = solver.solve(verbose=False)

    amp = torch.stack([s.amplitude for s in sols])
    wave_eq = WaveEquation(wf, space_order=2, damping_scale=1.0)
    sources = wave_eq.sources(geom)
    obs_traces = geom.extract_observations(amp)
    return SimpleNamespace(
        grid=g,
        freq=fs,
        source=src,
        geometry=geom,
        model=model,
        wavefield=wf,
        wave_eq=wave_eq,
        sols=sols,
        amp=amp,
        sources=sources,
        obs_traces=obs_traces,
    )


@pytest.fixture
def no_cuda(monkeypatch) -> None:
    """Pretend this machine has no CUDA device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
