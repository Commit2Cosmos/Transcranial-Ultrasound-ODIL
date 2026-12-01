"""``main.py --experiment <spec>`` runs at its launch commit, in a worktree,
whatever the tree's uncommitted changes.

Driven through ``main.main`` with the code's repository stood in by a throwaway
git repo. Its committed ``main.py`` is a shim running this code's entry point
with the worktree as the code's repository; the ``stub_uv`` fixture stands in
for ``uv``. Each launch solves the tiny runs for real.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

import main
from conftest import REPO_ROOT, commit_all, git
from odil_wave.experiment.worktree import PINNED_ENV
from test_experiment_launch import FAILING_FIRST, write_spec

# The committed entry point: this code's, run on the worktree it is in. With
# $EDIT_AFTER_RUN set, every run then writes that file, an uncommitted edit to
# the launching checkout made while the experiment runs.
SHIM_MAIN = textwrap.dedent(
    f"""\
    import os, sys
    from pathlib import Path

    sys.path.insert(0, {str(REPO_ROOT)!r})
    import main
    from odil_wave.experiment import runner

    edit = os.environ.get("EDIT_AFTER_RUN")
    if edit:
        real_run_inverse = runner.run_inverse

        def run_then_edit(config, run_dir, **kwargs):
            result = real_run_inverse(config, run_dir, **kwargs)
            Path(edit).write_text("an edit made during the launch\\n")
            return result

        runner.run_inverse = run_then_edit
    sys.exit(main.main(sys.argv[1:], repo_root=Path.cwd()))
    """
)

# An entry point that must never run: the launching checkout's uncommitted or
# a later commit's.
NOT_THIS_MAIN = 'raise SystemExit("ran main.py other than the launch commit\'s")\n'


@pytest.fixture
def repo(git_repo, stub_uv, monkeypatch) -> Path:
    """The throwaway repo with the shim entry point committed, launched as a
    user would (not already pinned)."""
    monkeypatch.delenv(PINNED_ENV, raising=False)
    (git_repo / "main.py").write_text(SHIM_MAIN)
    commit_all(git_repo, "entry point")
    return git_repo


def launch(repo: Path, spec: Path) -> int:
    return main.main(["--experiment", str(spec)], repo_root=repo)


def experiment(repo: Path) -> Path:
    return repo / "outputs" / "experiments" / "0001-reg"


def record(repo: Path) -> dict:
    return json.loads((experiment(repo) / "experiment.json").read_text())


def worktrees(repo: Path) -> int:
    return git(repo, "worktree", "list", "--porcelain").count("worktree ")


def test_a_dirty_checkout_launches_every_run_at_head(repo):
    spec = write_spec(repo)
    head = git(repo, "rev-parse", "HEAD")
    (repo / "main.py").write_text(NOT_THIS_MAIN)
    (repo / "untracked.py").write_text("x = 1\n")
    spec.write_text(spec.read_text().replace("1.0e-06", "5.0e-06"))

    assert launch(repo, spec) == 0

    assert record(repo)["commit"] == head
    assert [r["status"] for r in record(repo)["runs"]] == ["completed", "completed"]
    # The committed spec's values, not the uncommitted edit's.
    runs = sorted(p.name for p in (experiment(repo) / "runs").iterdir())
    assert runs == ["00_reg-0", "01_reg-1e-6"]
    assert worktrees(repo) == 1


def test_an_edit_during_the_launch_does_not_stop_later_runs(repo, monkeypatch):
    spec = write_spec(repo)
    edit = repo / "edited.txt"
    monkeypatch.setenv("EDIT_AFTER_RUN", str(edit))

    assert launch(repo, spec) == 0

    assert edit.is_file()
    assert [r["status"] for r in record(repo)["runs"]] == ["completed", "completed"]


def test_a_resume_from_another_head_runs_at_the_records_commit(repo):
    spec = write_spec(repo, sweep=[FAILING_FIRST])
    assert launch(repo, spec) == 1
    launched = record(repo)["commit"]
    marker = experiment(repo) / "runs" / "00_data-inf" / "marker"
    marker.write_text("from the first launch\n")
    (repo / "main.py").write_text(NOT_THIS_MAIN)
    commit_all(repo, "change the entry point")

    assert launch(repo, spec) == 1

    assert not marker.exists()  # the failed run ran again, at the launch commit
    assert record(repo)["commit"] == launched
    assert [r["status"] for r in record(repo)["runs"]] == ["failed", "completed"]
    assert worktrees(repo) == 1


def test_a_record_naming_no_commit_does_not_resume(repo, capsys):
    spec = write_spec(repo)
    assert launch(repo, spec) == 0
    path = experiment(repo) / "experiment.json"
    path.write_text(json.dumps({**record(repo), "commit": None}))
    before = path.read_bytes()

    assert launch(repo, spec) == 2

    assert "names no commit" in capsys.readouterr().err
    assert path.read_bytes() == before


def test_an_uncommitted_spec_does_not_launch(repo, capsys):
    spec = write_spec(repo, commit=False)

    assert launch(repo, spec) == 2

    assert "committed" in capsys.readouterr().err
    assert not (repo / "outputs").exists()
    assert worktrees(repo) == 1


def test_a_dry_run_runs_in_process_on_an_uncommitted_spec(repo, stub_uv):
    spec = write_spec(repo, commit=False)

    assert main.main(["--experiment", str(spec), "--dry-run"], repo_root=repo) == 0

    assert not stub_uv.exists()
    assert not (repo / "outputs").exists()
