## What and why

<!--
One or two sentences: what this changes and why. Write it for yourself in six months,
reading `git log` on develop: the merge commit links here, so this is the record.
-->

## How it was checked

<!--
CI runs ruff and the offline tests. Say what it cannot: commands you ran, a study run_id
and seed, a game played in the browser, `pytest -m live`, numbers before and after.
Write "CI only" if that is all.
-->

## Notes

<!--
Optional. Decisions taken and alternatives dropped, known gaps, follow-ups (also in
docs/STATUS.md), stacked on another branch. Delete this section if empty.
-->

## Checklist

<!-- Tick what applies; delete lines that do not. CI already checks lint, format and tests. -->

- [ ] `docs/STATUS.md` updated (what landed, what is left)
- [ ] README / AGENTS.md updated if rules, commands, architecture or gotchas changed
- [ ] Tests added or changed for new behaviour; numpy docstrings on new public objects
- [ ] Results layout changed: `SCHEMA_VERSION` bumped and `docs/results_schema.md` updated
- [ ] Coach prompt, tool descriptions or tool results changed: `uv run pytest -m live` passed
- [ ] Compiled solver changed: still agrees with the pure-Python reference
- [ ] Findings cite run_ids and seeds, and the dashboard was rebuilt (`uv run cardsim dashboard`)
- [ ] Release PR: version bumped in `pyproject.toml` and `cardsim.__version__`; tag and merge `main` back into `develop` after
