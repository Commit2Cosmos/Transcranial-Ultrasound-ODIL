# Finishing a branch

Open the records PR that lands the `exp/*` branch: the spec, the record and its results, plus a default change if the human gate made one.

## 1. Open the PR

Open one PR from `exp/NNNN-slug` to `main`, with a body holding `Closes #<issue>`. If the gate changed a default, say so in the body: it changes the Baseline of every later experiment.

## 2. Comment

Comment the record path (`docs/experiments/NNNN-slug.md`) and the PR on the Protocol issue. If the issue is a sub-issue of a wayfinder map and the gate changed a default, also comment on the map: the new default, and which open `experiment` issues quote the old Baseline.

## 3. Resolve on the map

If the issue is a sub-issue of a wayfinder map, append its line to the map's Decisions-so-far once the PR merges (`docs/agents/issue-tracker.md`, "Wayfinding operations", **Resolve**; the PR's `Closes` closes the issue). If the PR is still open at the end of the session, say that this step is pending.

Done when the PR is open, the comments are posted, and the map line is appended or reported pending.
