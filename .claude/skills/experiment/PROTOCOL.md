# Stage 1: Protocol

Turn the whole issue (body and every comment) into a pre-registered Protocol in the issue body. The body stays editable until launch.

## Body template

A Draft protocol and a Protocol share these sections, in this order, mirroring the record's first sections so the record can copy them:

```markdown
## Question
One sentence.

## Hypothesis
The prediction, any expected effect sizes, and the decision rule: which results keep or drop a feature under test, and whether a kept one becomes the default. An experiment choosing a default value states which result sets it.

## Design
The swept keys (dotted config keys), their values and why, the Baseline, what stays fixed (phantom, grid, bands, budgets), and per-band `n_iter` when bands or `n_iter` are swept. Several keys are a factorial sweep: every combination is a run.

## Assumptions and limitations
What the setup takes for granted (inverse crime, a single phantom, no seeds) and so cannot speak to.

## Context
The records, research and issues consulted; the record this follows up on.

## Chain
Only for an Experiment chain: the link issues, in order.
```

Metrics are tape columns (`COLUMNS` in `odil_wave/experiment/tape.py`), read at the final iterate from `summary.csv`. The record judges the outcome over all of them. An expected effect size (e.g. "`rmse_brain` drops by ≥ 5 m/s") sharpens that judgement.

## Writing a Draft protocol

Any session (wayfinder, research, a record's Follow-ups) may write one without this skill's other steps. The body starts with the marker line, then the template, with TBD wherever a blocker leaves a value open:

```markdown
**Draft Protocol.** Blockers: see the "blocked by" links.
```

Label it `experiment`, make it a sub-issue of its wayfinder map (if any), and add a native blocker for every issue it waits on, including its feature ticket. Leave it unassigned. Later input goes in comments; this stage folds it in.

## 1. Gather context

Read the issue body and every comment, the index in `docs/experiments/README.md`, the records that bear on the idea, and every research file and issue the issue links. If the idea follows up a record, that record's Follow-ups and Baseline are the starting point.

Done when you can name every source the Context section will list.

## 2. Settle the open points

Fill every section from the gathered context. Where a comment and the body disagree, the later one wins. A point is **open** when the sources leave it undetermined: a TBD, an effect size or decision rule nobody set, or two readings the sources don't choose between.

- No open points: continue without the user.
- Open points: grill the user on those only, one at a time.

Done when no section holds a TBD or an open point.

## 3. Pass the gate

- **Config-selectable.** Everything compared is selectable by config at one commit on `main`. A comparison that needs new code waits on a **feature under test**: a `ready-for-agent` ticket for an opt-in config key (ADR 0001, ADR 0005), which natively blocks this issue. If none exists, create it, add the blocker, and stop. Comparing two commits is not an experiment.

When per-band `n_iter` or the bands are swept, the Design settles every run's per-band `n_iter` (there is no budget field).

If a later question's Baseline depends on this one's findings, make it an **Experiment chain**: each later link is a Draft protocol issue natively blocked by the link before it, and this issue's Chain section lists them.

## 4. Write the issue

Replace the body with the Protocol (no marker line). Add the `experiment` label if missing. Then continue with [LAUNCH.md](LAUNCH.md).

Done when the issue carries the label, the assignment, and a body with every section filled and the gate met.
