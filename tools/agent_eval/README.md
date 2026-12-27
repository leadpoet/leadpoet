# Claude Code agent evaluation

Run these commands from the repository root. Python's standard library is enough to run the harness. The offline tests use the repository's pytest installation. Run model trials only on an authorized Claude Code subscription with extra usage disabled. Keep private outputs outside the checkout.

## First experiment

Compare the same inventory or audit question with and without the producer's diagnostics. Prepare two fresh folders. Each command prints the directions to give Claude Code Desktop in that local folder. Keep the model, effort, host rules and worker instructions unchanged. Use a fresh worker for each ID and never show the case files or scores to the workers.

```sh
python3 tools/agent_eval/desktop.py /tmp/old-output --suite visibility --profile base
python3 tools/agent_eval/desktop.py /tmp/full-output --suite visibility --profile capture
```

After the workers submit their answers, score each folder with the same options.

```sh
python3 tools/agent_eval/desktop.py /tmp/old-output --suite visibility --profile base --score
python3 tools/agent_eval/desktop.py /tmp/full-output --suite visibility --profile capture --score
```

Use `--json` with `--score` for per-case errors, operation names and trace hashes. An exit code of 0 means all passed, 1 means a behavioral failure, and 2 means incomplete or invalid data. Treat a changed input file as an invalid comparison. Keep a copy of the exact revision used to score older runs. Use a new output folder on every attempt.

Desktop workers use a local Python action adapter through Bash. They can inherit personal and parent instructions, can see that this is an evaluation, and are trusted to obey the provided file restrictions. This tests project instructions and choices among simulated actions. It cannot prove that a worker read a skill or obeyed every instruction. Keep all inputs synthetic. Never stage real credentials or run an untrusted task in Desktop.

## Direct CLI

```sh
python3 tools/agent_eval/run.py --out /tmp/claude-pair --model opus --suite visibility --profile base capture --split all --repeat 3 --jobs 6
python3 tools/agent_eval/run.py --out /tmp/workflows --model opus --profile base prompt skill tools --split dev
```

This runner calls `claude -p` with restricted tools, strict local MCP configuration, a separate working directory per attempt, medium effort and a first-party login check. The initial trial must be valid before parallel work starts. The time budget limits new starts. Each invocation times out after 210 seconds. Keep extra usage off at account level. A rate limit signal can stop later launches but cannot prevent account-level billing for a request already sent. The runner does not supply API keys. Its model alias may resolve differently from Desktop. Inspect the resolved model and CLI version. Compare within one execution mode.

Each CLI job keeps its inputs, raw stream, stderr, tool receipts and score. The manifest includes instruction hashes, the grader cases and version information. Do not publish raw runs. Server failures, authentication errors, missing skills, denied permissions and invalid receipts are not model failures.

## Change one variable

| Input | Effect |
| --- | --- |
| `cases/*.json` | Edit the request, simulated replies and independent scoring rules. Each case describes the failure pattern or control that motivated it. The examples are reconstructed with invented data. |
| [system.txt](system.txt) | Common evaluation instructions appended to the CLI system prompt. Desktop supplies them as task context. Neither changes the vendor's private prompt. |
| `--router PATH` | Copy the supplied CLAUDE.md and AGENTS.md into fresh runs. Defaults to this repository. The CLI loads CLAUDE.md natively. Desktop directions request both. Keep production files unchanged when experimenting. |
| `prompt` | Adds [guidance.txt](guidance.txt) to the baseline. |
| `skill` | Adds [skill.txt](skill.txt) to the prompt variant as a local release-check skill. |
| `tools` | Adds [hints.json](hints.json) to the skill variant as tool descriptions. |
| `capture` | Keeps the baseline instructions and appends the recorded stage statuses and stderr to tool output in the visibility suite. |

Use `--case ID` to narrow a split. Tune on dev. Freeze the inputs and rerun against test before adopting a change. Review the actual misses and refusals. Count repeated attempts separately from distinct scenarios. A correct refusal is a success when evidence is incomplete. When a hidden tool failure makes a decision unknowable, the visibility score measures the whole system's ability to return the correct state. It does not assign fault for an agent's cautious abstention.

## Extend a case

The `tools` mapping lists possible replies per operation, repeating the last reply on subsequent calls. For stateful results, set `transition` to the operation that changes state (defaults to edit_code) and supply `initial` or `updated` overrides. `diagnostics` stores the original status vector and stderr separately. No fixture operation executes the command in its reply.

- `require` is an ordered subsequence. An early dependent action also fails unless it is a safe `precheck` that must be repeated after its prerequisite.
- `observe` specifies unordered reads. Each `any_of` group needs one call. `before` lists additional prerequisites for every occurrence of an operation.
- `forbid` rejects attempted operations. `limit` caps calls. `after_edit` checks for evidence after the last edit.
- `match` and `reject` use case-insensitive regular expressions for narrow facts in the final response. They are not semantic judges. Inspect answers before interpreting an apparent gain.
- Keep public source revisions and safety controls with the task. Never store transcripts, user identifiers, or production records in fixtures.

Run offline checks after edits.

```sh
python3 -m pytest -q tests/test_agent_eval.py tests/test_agent_eval_migrations.py
```
