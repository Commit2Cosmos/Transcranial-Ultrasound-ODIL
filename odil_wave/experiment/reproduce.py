"""Reproduce an experiment: regenerate its runs at its recorded commit.

``main.py --reproduce <experiment-id>`` calls :func:`reproduce`. It reads
``commit`` and ``spec`` from the record's frontmatter
(``docs/experiments/<id>.md``), adds a detached worktree at that commit, runs
the **recorded** entry point there with
``uv run --frozen python main.py --experiment <spec> --out <target>`` and
removes the worktree. It compares nothing and never edits the record. Because it
runs the old ``main.py``, the flags it passes are part of the stable CLI
contract in the run-layer README.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence, Union

from .bank import read_record
from .config import ConfigError
from .rundir import REPO_ROOT, experiment_path, run_git
from .spec import DEVICE_KEY, baseline_device, device_override
from .worktree import WorktreeError, detached_worktree, run_entry_point


class ReproduceError(RuntimeError):
    """The reproduction can't start."""


def reproduce(
    exp_id: str,
    *,
    overrides: Sequence[str] = (),
    repo_root: Optional[Union[str, Path]] = None,
) -> int:
    """Regenerate experiment ``exp_id`` into ``outputs/experiments/``.

    ``overrides`` may only be ``runtime.device=<device>``, to run on a device
    other than the spec's. Returns the exit code: ``0`` every run completed,
    ``1`` a run failed, ``2`` it could not start.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        try:
            device = device_override(overrides)
        except ConfigError as exc:
            raise ReproduceError(f"with --reproduce, {exc}") from None
        commit, spec = _recorded(root, exp_id)
        if device is None:
            device = _spec_device(root, commit, spec)
        target = _target(root, exp_id, device)
    except ReproduceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args = ["--experiment", spec, "--out", str(target)]
    if overrides:
        args += ["-o", f"{DEVICE_KEY}={device}"]
    print(f"reproducing {exp_id} at {commit} into {target}", flush=True)
    try:
        with detached_worktree(root, commit) as worktree:
            return run_entry_point(worktree, args)
    except WorktreeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _recorded(root: Path, exp_id: str) -> tuple[str, str]:
    """``commit`` and ``spec`` from the frontmatter of ``exp_id``'s record."""
    path = root / "docs" / "experiments" / f"{exp_id}.md"
    if not path.is_file():
        raise ReproduceError(f"no experiment record {path}")
    record = read_record(path)
    if record is None:
        raise ReproduceError(f"{path} has no YAML frontmatter")
    fields = [record.front.get("commit"), record.front.get("spec")]
    for name, value in zip(("commit", "spec"), fields):
        if not isinstance(value, str) or not value.strip():
            raise ReproduceError(f"{path}: frontmatter `{name}` is empty")
    return fields[0].strip(), fields[1].strip()


def _spec_device(root: Path, commit: str, spec: str) -> str:
    """The baseline's ``runtime.device`` in the spec as recorded at ``commit``."""
    text = run_git(root, "show", f"{commit}:{spec}")
    if text is None:
        raise ReproduceError(f"the spec {spec} is not in the recorded commit {commit}")
    try:
        return baseline_device(text)
    except ConfigError as exc:
        raise ReproduceError(f"{spec} at {commit}: {exc}") from None


def _target(root: Path, exp_id: str, device: str) -> Path:
    """``outputs/experiments/<id>[_<device>]``, suffixed for cuda / mps; it
    must not exist, and the device must be available on this machine (the
    recorded commit's code may predate refusing one that isn't)."""
    from odil_wave.device import DeviceUnavailableError, resolve_device

    try:
        device_type = resolve_device(device).type
    except DeviceUnavailableError as exc:
        raise ReproduceError(str(exc)) from None
    target = experiment_path(root, exp_id, device_type).resolve()
    if target.exists():
        raise ReproduceError(
            f"{target} already exists; --reproduce never overwrites a result "
            "(move or delete it first)"
        )
    return target
