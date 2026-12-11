# Prospecting campaign planner

The planner is owned by `scripts/prepare_prospecting_campaign.py` and `tests/lab_arena/prospecting_campaign_test.py`. What it cannot tell you:

Ordinals 400 onward are fresh surface draws, not new tasks. Each of P7–P10 has
200 registered patterns and `case_pattern = ordinal % 200`. Ordinals 400–599
redraw exactly the patterns used by training ordinals 0–199, reserved
development ordinals 200–399 and the held-out panels; only the random surface
details differ. The campaign adds no new patterns, so its results are not
independent of those panels.

`--kimi` has no default. The registered teacher set includes Kimi K3.1 Pro,
whose output-use terms for training are an open owner decision, so the operator
must pass `--kimi include` or `--kimi exclude`. The registered pilot-wedge
program pins all six teachers and cannot drop one, so `--kimi exclude` refuses
and publishes nothing. A Kimi-free campaign needs its own registered program.

## Scope and evidence

P7–P10 are registered synthetic programs, not authority to scrape Leadpoet,
DeepLine, customer systems, or live web data. Any live research route requires
its own private grant and terms. Raw prompts, trajectories, tool payloads,
account data, weights, and provider logs stay in approved private storage.
Git records only the planner, tests, and this operating contract.

Use the registered held-out panel for component regression and the separate
sealed campaigns for the end-to-end claim. Because the held-out panels draw from
the same 200 patterns per family as this campaign, a component gain after
training on these rows may reflect pattern familiarity; it is not independent
generalization evidence.
