# Contributing

1. Create a focused branch and add tests with behavior changes.
2. Run `make format`, `make test`, `make staging`, and relevant data/model tests.
3. Add an ADR when changing lifecycle state, data contracts, gate policy, persistence,
   deployment semantics, or drift statistics.
4. Never include generated metrics unless the raw measurements, configuration, commit,
   and environment metadata are committed with them.
5. Use conventional, architectural commit messages; do not combine unrelated milestones.

Gate-threshold changes require a rationale and a before/after evaluation report. A passing
automated gate authorizes staging only; production still requires an identified approver.

