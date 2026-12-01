"""Running the entry point at a commit, in a detached worktree with that
commit's locked environment.

A launch (``--experiment``, in ``launch.py``) and ``--reproduce`` run
``uv run --frozen python main.py <args>`` there, so uncommitted changes never
reach the runs. The run comparison (``compare.py``) checks out its ref the same
way but runs scratch runs, capturing their output. Entry points:
:func:`detached_worktree`, :func:`run_entry_point`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from .rundir import run_git

# Set in the entry point's environment: ``--experiment`` then runs in-process
# instead of adding another worktree. An environment variable, not a flag, so
# a commit's ``main.py`` from before it existed (a resume or a reproduction
# at that commit) ignores it rather than refusing an unknown argument.
PINNED_ENV = "ODIL_WAVE_PINNED"


class WorktreeError(RuntimeError):
    """The commit can't be checked out, or ``uv`` can't be run."""


@contextmanager
def detached_worktree(repo_root: Path, commit: str) -> Iterator[Path]:
    """A detached worktree of ``repo_root`` at ``commit``, removed on exit;
    :class:`WorktreeError` if ``commit`` can't be checked out."""
    tmp = Path(tempfile.mkdtemp(prefix="odil-wave-"))
    worktree = tmp / "worktree"
    try:
        if (
            run_git(repo_root, "worktree", "add", "--detach", str(worktree), commit)
            is None
        ):
            raise WorktreeError(
                f"can't check out commit {commit} (fetch it: an experiment's "
                "launch commit is tagged launch/<id>)"
            )
        yield worktree
    finally:
        run_git(repo_root, "worktree", "remove", "--force", str(worktree))
        shutil.rmtree(tmp, ignore_errors=True)


def run_entry_point(worktree: Path, args: Sequence[str]) -> int:
    """Run ``main.py <args>`` in ``worktree``'s locked environment and return
    its exit code: ``0``, ``1`` or ``2`` as it exits, ``1`` for anything else
    (a crash, a signal). :class:`WorktreeError` if ``uv`` can't be run."""
    command = ["uv", "run", "--frozen", "python", "main.py", *args]
    try:
        process = subprocess.Popen(
            command, cwd=worktree, env={**os.environ, PINNED_ENV: "1"}
        )
    except OSError as exc:  # no uv on PATH
        raise WorktreeError(f"can't run {command[0]!r}: {exc}") from None
    while True:
        try:
            code = process.wait()
            break
        except KeyboardInterrupt:
            # Ctrl-C reached the child too: wait while it records the
            # interrupted run, rather than killing it mid-write.
            continue
    return code if code in (0, 1, 2) else 1
