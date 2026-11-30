"""Tests for the ``main.py`` CLI entry point."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from odil_wave.experiment import load_config_file, resolve_config

from conftest import TINY_RUN_CONFIG

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import main  # noqa: E402


def _dotted_overrides(cfg: dict, prefix: str = "") -> list:
    """Flatten a nested config into ``a.b=<json>`` CLI overrides, one per leaf."""
    out = []
    for key, val in cfg.items():
        dotted = f"{prefix}{key}"
        if isinstance(val, dict) and val:
            out += _dotted_overrides(val, dotted + ".")
        else:
            out.append(f"{dotted}={json.dumps(val)}")
    return out


@pytest.fixture
def run_config_file(tmp_path) -> Path:
    """The tiny run config written to a YAML file."""
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(TINY_RUN_CONFIG))
    return path


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main.main(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--config" in out
    assert "--print-defaults" in out


def test_print_defaults_prints_the_default_config(tmp_path, capsys):
    """--print-defaults prints YAML that resolves to the default config."""
    assert main.main(["--print-defaults"]) == 0
    printed = tmp_path / "defaults.yaml"
    printed.write_text(capsys.readouterr().out)

    resolved = resolve_config(load_config_file(printed)).to_dict()
    assert resolved == resolve_config({}).to_dict()
    assert "model_preconditioner: none" in printed.read_text()


def test_dry_run_default_config(capsys):
    code = main.main(["--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert "n_transducers=76" in out
    assert "bands (1):" in out
    assert "[dry-run] configuration is valid; no artifacts written." in out


def test_dry_run_prints_the_constraint_report(capsys):
    """The summary names the stencil order and source width, and the table
    has a row per check, the default passing every one."""
    assert main.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "space_order=4" in out and "sigma_s=0.0025" in out
    assert "constraint checks:" in out
    rows = {
        line.split()[0]: line.split()[-1]
        for line in out.splitlines()
        if line.startswith("  ") and len(line.split()) > 1
    }
    assert rows["dispersion"] == "ok" and rows["ring_sampling"] == "ok"
    assert rows["temporal_nyquist"] == "ok" and rows["pml_width"] == "ok"
    assert "[warning]" not in out


def test_dry_run_with_config_file(run_config_file, capsys):
    code = main.main(["--config", str(run_config_file), "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert "interior=[20, 20]" in out
    assert "bands (1):" in out


def test_override_applies(run_config_file, capsys):
    code = main.main(
        [
            "--config",
            str(run_config_file),
            "--override",
            "optimiser.n_iter=40",
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "n_iter=40" in out


def test_no_config_runs_the_default_config(tmp_path, git_repo):
    """Without --config a run starts from the default config (overrides keep it
    tiny)."""
    overrides = _dotted_overrides(TINY_RUN_CONFIG)
    overrides.append("optimiser.n_iter=2")
    argv = ["--out", str(tmp_path / "no_config")]
    for o in overrides:
        argv += ["--override", o]
    assert main.main(argv, repo_root=git_repo) == 0

    resolved = load_config_file(tmp_path / "no_config" / "config_resolved.yaml")
    assert resolved == resolve_config({}, overrides=overrides).to_dict()


def test_malformed_override_returns_config_error(run_config_file, capsys):
    code = main.main(["--config", str(run_config_file), "--override", "no-equals-sign"])
    err = capsys.readouterr().err
    assert code == 2
    assert "config error:" in err


def test_unknown_override_key_returns_config_error(run_config_file, capsys):
    code = main.main(
        [
            "--config",
            str(run_config_file),
            "--override",
            "not_a_real_section.x=1",
        ]
    )
    err = capsys.readouterr().err
    assert code == 2
    assert "config error:" in err


def test_missing_config_file_raises(tmp_path):
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        main.main(["--config", str(missing), "--dry-run"])


@pytest.mark.usefixtures("no_cuda")
def test_a_device_this_machine_lacks_is_refused(
    run_config_file, tmp_path, git_repo, capsys
):
    out = tmp_path / "run"
    argv = ["--config", str(run_config_file), "-o", "runtime.device=cuda"]

    assert main.main([*argv, "--out", str(out)], repo_root=git_repo) == 2

    assert "runtime.device=cpu" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.usefixtures("no_cuda")
def test_a_dry_run_accepts_a_device_this_machine_lacks(run_config_file):
    """A config may be written on one machine and run on another."""
    argv = ["--config", str(run_config_file), "-o", "runtime.device=cuda"]

    assert main.main([*argv, "--dry-run"]) == 0
