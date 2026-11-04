# Project working instructions

## Persistent activity logging

Canonical log directory: `/Users/patrick15yao/Documents/CMU/Course_/2026Fall/LLM_System/GP/log/`.
Do not create a log directory inside the code repository.

The user explicitly requires detailed, ongoing logs without reminders. For every
substantive project task, create or update a `.log` file under `../log/` (the GP-level log directory) as part of
the work, including read-only investigation, implementation, debugging, tests,
experiments, and report preparation. Do not ask permission to maintain these logs.

Before working, read `../log/INDEX.log` and the most relevant recent logs. Use the
existing hierarchy and add subdirectories when helpful. Use descriptive filenames
with dates; record timestamps with their time zone. Keep logs useful for another
agent's handoff and for writing the course reports.

Record the objective/request, starting revision and relevant working-tree state,
what was inspected or changed, concrete commands/configuration, why decisions
were made, results and evidence paths, limitations, and remaining work. Distinguish
observations, historical evidence, inferences, and plans. Never claim a test or GPU
experiment ran unless it actually ran. Preserve failed attempts and explain fixes.
Record concise decision rationale, not private internal deliberation. Do not log
credentials, tokens, or sensitive environment contents.

For experiments, also record source/build identity, hardware/software environment,
shapes/precision/masks, seeds, references/tolerances, warmup/repeats, timing scope,
raw result paths, errors, and performance/memory measurements when available.
Mark unavailable fields explicitly rather than inventing them. Reference existing
raw artifacts instead of copying large datasets into logs.

Preserve historical logs: append dated corrections when conclusions change. Keep
`../log/INDEX.log` current when adding important entries. Finish each task log with
the outcome and actionable handoff. Logging authorization does not authorize
unrequested experiments, remote jobs, or changes beyond the user's task.

## Git operations

As stated in README.md, AI agents must not execute `git commit` (including
`git commit -m`) or `git push`. Humans perform these operations manually.
