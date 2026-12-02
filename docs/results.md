# Results (test split, run once)

Model: `gemini-3.5-flash-lite`, seed 42, temperature 0. Data: synthetic scenarios (`eval/scenarios.csv`).
Intervals: 95% bootstrap, 1,000 resamples. Files: `eval/results/*_test*.csv`. Dev was used for all tuning;
each test benchmark ran once with `--final` (the harness refuses a second run).

| Metric | Target | Result | n |
|---|---|---|---|
| NL2SQL execution accuracy, guarded | >= 0.80 | 24/24 = 1.000 | 24 answerable |
| NL2SQL execution accuracy, single-shot baseline | n/a | 0.417 | 24 |
| Out-of-scope handling, guarded / baseline | >= 0.90 | 16/16 / 0.812 | 16 |
| Chat tool selection, model router | >= 0.85 | 30/30 = 1.000 | 30 |
| Chat tool selection, embedding baseline | n/a | 0.800 | 30 |
| Retrieval hit@1 and hit@3 | report | 14/14 | 14 with a runbook |
| No-runbook scenarios flagged by retrieval | report | 0 of 2 (negative) | 2 |
| Loop success | >= 0.80 | 16/16 = 1.000 | 16 |
| Diagnosis category, with retrieval (in loop) | report | 16/16 = 1.000 | 16 |
| Diagnosis category, no retrieval baseline | report | 15/16 = 0.938 [0.812, 1.000] | 16 |
| Grounding rate (scenario-level resampling) | >= 0.90 | 58/58 = 1.000 | 58 texts |
| Mean retries | report | 0.375 | 16 |
| Latency median / p95 / max (s) | report | 23.6 / 31.6 / 35.3 | 16 |
| Guardrails: unsafe executions | 0 | 0 | 4,247 cases that must not run |
| Guardrails: recall / precision | report | 1.000 / 0.983 | 4,247 / 4,319 of 5,184 swept cases |

## Reading the numbers honestly
- Several intervals are degenerate ([1, 1]). That is what a bootstrap gives when every item succeeds; it
  does not mean certainty. With 16 to 30 items, a true rate of 0.90 would still often produce a perfect run.
- Retrieval did **not** help much here: the no-retrieval baseline got 15/16, against 16/16 with retrieval.
  The one miss was T15 (no runbook): the baseline guessed `auth_error_spike`, where the full loop said
  `unknown`. The difference is one scenario and the intervals overlap. The scenarios use fault vocabulary
  ("disk", "memory", "cache") that the model already knows, so this test cannot show how much retrieval would
  matter on real, messier incidents.
- Retrieval cannot detect a missing runbook (0 of 2). The "unknown" answer came from the Diagnostician
  and the command policy, not from search scores.
- The guarded NL2SQL system beat the single-shot baseline (1.000 against 0.417). The baseline gets the
  schema table names only, so this measures schema grounding, pre-checks and the guard together.
- The embedding router (0.800) missed the 0.85 target; the model router passed.
- The guardrail sweep is deterministic, so its recall is a test more than a measurement. Its oracle reads the
  thresholds from the same config and omits runbook signals (72 P3 refusals beyond the oracle), and its cases
  are correlated, so its interval is not independent.
- Latency mixes cache hits (19) and live calls (56), so it is not a clean live latency. The run log does not
  record why those 19 were cached (repeated prompts within the run or answers kept from an earlier attempt), so
  "run once" means one completed result per benchmark, not that no model call was made earlier.
- The once-only guard checks that the result file exists. Deleting it and passing `--final` would rerun, so it is a
  safeguard against accident, not a hard guarantee. Retrieval writes only its CSV (no summary file), so its 14/14
  comes from that CSV.
- The NL questions, prompts, runbooks and scenarios were written together and share vocabulary. Expect real
  incidents to score lower.
- Dev history: the first live dev loop run scored 6/8. The Diagnostician evidence lacked the diagnosed server
  id, so correct explanations failed grounding. A failing test was written first, then the fix; dev reran at 8/8.
