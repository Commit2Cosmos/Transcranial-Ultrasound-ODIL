# Experiment bank

One **experiment record** per launched experiment (see `GLOSSARY.md`), including
aborted and inconclusive ones, so negative results are banked. The bank holds only records the user still
considers current; a record is a snapshot pinned to its `commit`. Read the
index below first.

- **Record**: `NNNN-slug.md`, copied from [`TEMPLATE.md`](TEMPLATE.md). The
  **experiment id** `NNNN-slug` is 4-digit and unique, reserved at launch,
  and shared by the experiment spec (`configs/experiments/NNNN-slug.yaml`), the
  experiment directory and `--reproduce NNNN-slug`. Its number is the lowest
  one no spec, `exp/*` branch name or `launch/*` tag holds. A branch holds
  only its own records, and stale records are deleted, so the bank has gaps. An aborted record can be brief:
  the question, what happened and why it stopped.
- **Committed results**: `NNNN-slug/` holds `experiment.json`, `summary.csv` and
  up to 3 key PNGs under their standard filenames. Everything else is
  regenerated with `--reproduce` / `--postprocess`.
- **Lifecycle**: the body is frozen once the record's PR merges (typo fixes
  allowed); a wrong analysis is fixed by a new record whose Context names the
  old one. Only the user deletes a record, when they judge it stale; git
  history keeps it. Agents never delete or annotate records.
- **Index**: generated from the frontmatter by
  `uv run python -m odil_wave.experiment.bank`. `--check` validates only
  (required fields, no unknown fields, unique id numbers) and runs in CI through
  `tests/test_experiment_bank.py`.

## Maintaining the bank

After writing or updating a record, run
`uv run python -m odil_wave.experiment.bank` to regenerate the index below.

## Index

<!-- index:start -->
| id | question | variables | answer |
|---|---|---|---|
| [0001-default-data-weight](0001-default-data-weight.md) | Default data weight at 125², and does the best weight align in λ̃ or in w_d across 60–120 kHz? | continuation.bands, loss.weights.data | No w_d beats the homogeneous start on rmse_brain, so the rule keeps w_d = 1; transfer inconclusive (argmin at the no-op grid end). |
<!-- index:end -->
