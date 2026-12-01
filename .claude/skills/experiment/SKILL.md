---
name: experiment
description: Walk an experiment from Protocol issue through launch to experiment record, or reproduce one. Use when the user wants to design, launch, record or reproduce an experiment, or names an experiment issue or id.
argument-hint: "[<issue#> | <experiment-id> | <loose idea> | reproduce <id>]"
---

# /experiment

Drives one **experiment** (`GLOSSARY.md`) through its lifecycle: **Draft protocol** → **Protocol** → spec, probe, runs → experiment record → human gate → records PR. The stage comes from the artifacts that exist; there are no stage labels. Conventions for records and the bank live in `docs/experiments/README.md`; the CLI contract lives in `odil_wave/experiment/README.md`, "Experiments". Both are the source of truth: read them, don't restate them.

The session runs **autonomously**. The user is needed only where a stage says so: a grilling on points the issue leaves open, a probe estimate over 1 h, and the human gate.

## Ground rules

- `gh` operations follow `docs/agents/issue-tracker.md`.
- The `experiment` label means **this issue's body is a Draft protocol or a Protocol**. Experiment issues carry no triage labels. Inside a wayfinder map, `experiment` is a ticket type (`docs/agents/issue-tracker.md`, "Wayfinding operations").
- **Blocked issues are never worked.** Check open native blockers first (`docs/agents/issue-tracker.md`, "Count open blockers"); if any is open, say which and stop.
- **Claim** the issue by assigning it to `@me` as the session's first write on it.
- A **feature under test** is built separately, by `/implement`, as an opt-in config key on `main` (ADR 0005). Its ticket natively blocks the experiment.
- Speak in glossary terms: Draft protocol, Protocol, Baseline, Experiment spec, Experiment id, Probe run, Experiment chain, Experiment record.

## Work out the stage

Resolve the argument, then take the first stage whose condition holds:

- `reproduce <id>` → [REPRODUCE.md](REPRODUCE.md).
- A loose idea, or nothing → [PROTOCOL.md](PROTOCOL.md) for a new issue. With no argument, first list open, unblocked `experiment` issues and ask which one, or whether to start a new one.
- An issue number → read it with its comments.
- An experiment id → find its spec (`git show launch/<id>:configs/experiments/<id>.yaml`, after `git fetch origin --tags`); its `issue` field names the issue.

For an issue:

| What exists | Stage |
|---|---|
| No `experiment` label, a body starting `**Draft Protocol.**`, a body missing a Protocol section, or a gate unmet | [PROTOCOL.md](PROTOCOL.md) |
| A Protocol, no comment starting ``Launched `<id>` `` whose tag `launch/<id>` exists | [LAUNCH.md](LAUNCH.md) |
| A launch comment, no record `docs/experiments/<id>.md` on the experiment's branch | [RECORD.md](RECORD.md) |
| A record on an `exp/*` branch, no PR | [RECORD.md](RECORD.md) §6 (the human gate; its answers may already be on the issue) |
| A record on an `exp/*` branch, a PR open | [FINISH.md](FINISH.md) §3 |
| A record on `main` | Done: say so and give the record path |

The launch comment's first line names the id; the experiment's branch is the `exp/*` branch containing `launch/<id>` (`git branch -a --contains launch/<id>`).

Read only the stage file you land on. A stage file names the next one when the session continues into it.
