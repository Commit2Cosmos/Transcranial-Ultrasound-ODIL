"""Running the entry point at a commit, in a detached worktree with that
commit's locked environment.

A launch (``--experiment``, in ``launch.py``) and ``--reproduce`` call
:func:`run_at_commit`, so uncommitted changes never reach the runs. The run
comparison (``compare.py``) uses :func:`detached_worktree` alone and runs its
own command there. :func:`is_pinned` tells the entry point it already runs in
such a worktree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
_PINNED = "1"


def is_pinned() -> bool:
    """Whether this process is the entry point :func:`run_at_commit` started."""
    return os.environ.get(PINNED_ENV) == _PINNED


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


def run_at_commit(repo_root: Path, commit: str, args: Sequence[str]) -> int:
    """Run ``commit``'s ``main.py <args>`` in a detached worktree of
    ``repo_root`` with that commit's locked environment; return its exit code:
    ``0``, ``1`` or ``2`` as it exits, ``1`` for anything else (a crash, a
    signal), ``2`` if the commit can't be checked out or ``uv`` can't be run."""
    try:
        with detached_worktree(repo_root, commit) as worktree:
            return _run_entry_point(worktree, args)
    except WorktreeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run_entry_point(worktree: Path, args: Sequence[str]) -> int:
    command = ["uv", "run", "--frozen", "python", "main.py", *args]
    try:
        process = subprocess.Popen(
            command, cwd=worktree, env={**os.environ, PINNED_ENV: _PINNED}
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
