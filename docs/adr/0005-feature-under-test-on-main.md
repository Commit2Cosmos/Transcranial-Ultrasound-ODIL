# A feature under test lands on `main` before its experiment, opt-in

A feature under test is built with `/implement` from its own `ready-for-agent` ticket and merged to `main` behind a config key whose default keeps current behaviour (ADR 0001). Its experiment issue is natively blocked by that ticket, and the experiment's `exp/*` branch carries only the spec and the record. We chose this over building the feature on the `exp/*` branch inside the experiment session because experiments are run by agents, and a feature build is implementation work that belongs in its own reviewed session: wayfinder plans, `/implement` builds, `/experiment` measures. The cost is that a feature found ineffective reaches `main` first and has to be removed afterwards.

Rejected alternatives:

- **Build the feature on `exp/*` in the experiment session** (the old LAUNCH §2): mixes building and measuring in one session, and needed a second, docs-only branch to land a dropped feature's records without its code.
- **`/implement` opens its PR against `exp/*`**: `/implement` branches from and merges to `main`, and FINISH would keep its two paths.
- **A periodic sweep for unused features**: the human gate files the removal ticket at once instead, so the backlog is the list.

## Consequences

- At the human gate, a dropped feature gets a "Remove `<key>`" `ready-for-agent` ticket; until it lands, the key is a known exception to "No leftovers" (`CODING_STANDARDS.md`).
- A kept feature stays opt-in unless the gate makes it the default, in the record PR.
- Removing a feature never breaks `--reproduce`: the record pins its launch tag.
