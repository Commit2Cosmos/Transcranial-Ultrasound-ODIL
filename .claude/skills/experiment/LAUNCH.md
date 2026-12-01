# Stage 2: Spec, probe, launch, run

Turn the Protocol into a committed, tagged experiment spec, post the launch comment, and run the experiment. The spec format and the flags are in `odil_wave/experiment/README.md`, "Experiments"; the spec's rules are enforced in `odil_wave/experiment/spec.py`.

Before starting, re-check the open blockers and the Protocol's gate (config-selectable on `main`; see [PROTOCOL.md](PROTOCOL.md) §3). If either fails, go back to the Protocol stage.

## 1. Reserve the id

The experiment id is `NNNN-slug`: the lowest number not used in `configs/experiments/` on `main` or on any `exp/*` branch, `exp/*` branch name, or `launch/*` tag, so parallel experiments can't collide and a number is never reused:

```bash
git fetch origin --tags --prune
{ for ref in origin/main $(git for-each-ref --format='%(refname:short)' refs/heads/exp/ refs/remotes/origin/exp/); do
    git ls-tree --name-only "$ref" configs/experiments/
  done; git for-each-ref --format='%(refname:short)' refs/heads/exp/ refs/remotes/origin/exp/; git tag -l 'launch/*'; } \
  | sed -nE 's|.*/([0-9]{4})-.*|\1|p' | sort -nu | awk '$1 == n + 1 {n++; next} {exit} END {printf "%04d\n", n + 1}'
```

The slug is a few lowercase kebab-case words from the Question. The launch's own `id` check only sees the current tree, so this rule is the one that matters.

## 2. Branch

Create `exp/NNNN-slug` from `origin/main`. Every experiment gets its own branch; it carries only the spec and the record.

## 3. Write the spec

`configs/experiments/NNNN-slug.yaml` with `schema_version: 2`, `id`, `issue` (the Protocol issue), an inline `baseline` holding only values that differ from the default config, and a `sweep` with one axis per swept key: its key, values (in the Design's order) and labels. Exactly one run resolves to the Baseline.

Validate with `uv run python main.py --experiment configs/experiments/NNNN-slug.yaml --dry-run` until it exits 0.

## 4. Probe

`uv run python main.py --experiment configs/experiments/NNNN-slug.yaml --probe` times a Probe run and prints a per-run and total estimate for this machine and device.

- Total ≤ 1 h: continue without the user.
- Total > 1 h: show the user both estimates and ask. If they find it too long, revise the Design (edit the issue body; it is not frozen yet), update the spec, and dry-run and probe again.

Done when the total is ≤ 1 h or the user accepts it.

## 5. Commit, tag, push

Commit the spec as `exp: launch NNNN-slug (#<issue>)`. That commit is the launch commit: the launch runs at it, ignoring uncommitted changes. Tag it and push both:

```bash
git tag -a launch/NNNN-slug -m "Launch NNNN-slug (#<issue>)"
git push -u origin exp/NNNN-slug launch/NNNN-slug
```

The tag keeps the launch commit fetchable after the branch is deleted, squashed or rebased, so `--reproduce` always finds the record's `commit`.

## 6. Launch comment

Post on the Protocol issue:

```markdown
Launched `NNNN-slug`

- commit: `<full sha>` (tag `launch/NNNN-slug`)
- spec: `configs/experiments/NNNN-slug.yaml`
- command: `uv run python main.py --experiment configs/experiments/NNNN-slug.yaml`
- estimate: <per run>; total <h:mm:ss> (probe on <device>)

This comment freezes the Protocol. Later changes go in the record's Deviations from protocol.
```

From here the Protocol is **frozen**: any change goes only in the record's *Deviations from protocol*, and GitHub's edit history is the audit trail.

## 7. Run

Run the command with the launch commit checked out (in the background, waiting for its exit), one experiment at a time (never beside another `main.py` or `compare`). Edits made meanwhile don't reach its runs. Re-running the same command, from any checkout, resumes failed or interrupted runs at the launch commit.

If the user will run it elsewhere instead, give them the command (add `-o runtime.device=<device>` for a device other than the spec's), tell them to bring the experiment directory back under `outputs/experiments/` and call `/experiment NNNN-slug`, and end the session.

Done when the command exits. Continue with [RECORD.md](RECORD.md).
