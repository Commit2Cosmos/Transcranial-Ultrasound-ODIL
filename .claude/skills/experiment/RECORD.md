# Stage 3: Record

Write the experiment record, commit it with its results on the experiment's `exp/*` branch, and put the human gate to the user. Record conventions (frontmatter, sections) are in `docs/experiments/README.md` and `TEMPLATE.md`.

## 1. Check the runs

Check out the experiment's branch. Find the experiment directory, `outputs/experiments/NNNN-slug[_<device>]/`; if it isn't on this machine, ask the user where it is. Read `experiment.json`:

- `commit` must equal `git rev-parse launch/NNNN-slug^{commit}`. If it doesn't, stop and ask the user: the runs didn't use the launch commit.
- `status: running`, or any run `pending`: the experiment hasn't finished. Re-run the launch command, which resumes it ([LAUNCH.md](LAUNCH.md) §7), then start this stage again.

## 2. Settle the outcome

- Every run `completed`: the outcome is **answered** if the data decides the Hypothesis, **inconclusive** if it doesn't.
- A run `failed` or `interrupted`: **answered** when the question is still decidable (missing runs go under Deviations); **inconclusive** when the runs completed but don't decide it; **aborted** for a brief record (the question, what happened, why it stopped). A fix that needs a code change can't resume, since resume works only at the same commit: the id stays used, and the retry is a new experiment whose Context names this one.

## 3. Draft

Copy `TEMPLATE.md` to `docs/experiments/NNNN-slug.md` and draft every part:

- **Frontmatter** from `experiment.json` (`commit`, `device`, `variables` = `sweep_keys`, comma-separated), the Protocol issue (`issue`, `title`, `baseline`) and the outcome; `experiment_dir` is the directory's repo-relative path.
- **Question, Hypothesis, Design, Assumptions and limitations**: copied from the Protocol issue body.
- **Deviations from protocol**: failed or missing runs, a device other than the spec's, and any edit to the issue body after the launch comment. GitHub's edit history shows those: `gh api graphql -f query='{repository(owner:"Commit2Cosmos",name:"Transcranial-Ultrasound-ODIL"){issue(number:<n>){lastEditedAt}}}'` later than the comment means an edit. "None." otherwise.
- **Results**: the `summary.csv` table (label, the swept-key columns, `is_baseline`, status, the metrics the conclusions weigh, `n_evaluations`, `wall_s`), the baseline run's first start row (first row of `runs/<baseline dir>/tape.csv`) as reference, then up to 3 PNGs from the experiment's `figures/`.
- **Conclusions supported**: a judgement over all reported metrics, each bullet citing a row, column or figure. Where the Protocol names an expected effect size, say whether it was met.
- **Conclusions not supported**, **Surprises**, **Follow-ups** (each with a proposed Baseline; for a chain, the next link comes from the Chain section).

## 4. Record attachments

Copy `experiment.json`, `summary.csv` and the PNGs the Results cite (at most 3, standard filenames) into `docs/experiments/NNNN-slug/`, and point the Results' image links there.

## 5. Index and commit

Run `uv run python -m odil_wave.experiment.bank`, then `uv run python -m odil_wave.experiment.bank --check` until it exits 0. Commit the record, its directory and the README as `exp: record NNNN-slug (#<issue>)`, and push the branch.

## 6. Human gate

The one decision that is the user's. From the record and the Protocol's decision rule, propose:

- **Kept or dropped**, for a feature under test. A dropped one gets a "Remove `<key>`" `ready-for-agent` ticket (ADR 0005).
- **If kept: default or not.** A new default changes the Baseline; the record PR then makes the change.
- For an experiment choosing a default value: the value, made the default in the record PR.
- **Follow-ups**, each with a proposed Baseline; for a chain, the next link comes from the Chain section.

Show the user the record's Results, Conclusions and Surprises with the proposals, and settle each with them. If the user is absent (an AFK session), post the proposals on the issue as a comment starting `Human gate` and end the session; `/experiment <id>` resumes here once the user has answered on the issue.

Done when the user has answered every proposal.

## 7. Act on the answers

- Dropped: create the removal ticket, labelled `ready-for-agent`, citing the record.
- New default: commit the default change on the branch (ADR 0001 names its owner), as `exp: default from NNNN-slug (#<issue>)`.
- Each approved Follow-up: a Draft protocol issue ([PROTOCOL.md](PROTOCOL.md), "Writing a Draft protocol") seeded with its Question, Baseline and a Context line naming this record, a sub-issue of this issue's map if any, natively blocked by this issue.

Then continue with [FINISH.md](FINISH.md).
