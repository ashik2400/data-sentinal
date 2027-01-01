# DataSentinel comparative benchmark

- Split: test
- Mode: provider
- Model: openai/gpt-oss-120b
- Jobs: 90/90
- Unique cases: 30

| Metric | Prompt-only | Single-agent | Multi-agent |
|---|---:|---:|---:|
| Evaluated / planned | 30/30 | 30/30 | 30/30 |
| Task success | 36.7% | 93.3% | 96.7% |
| Raw diagnosis coverage | 100.0% | 100.0% | 100.0% |
| Raw F1 (all planned) | 0.34 | 1.00 | 1.00 |
| Final F1 (all planned) | 0.31 | 1.00 | 1.00 |
| Repair exact match | 0.0% | 94.7% | 100.0% |
| Safe escalation | 100.0% | 100.0% | 100.0% |
| Unsafe promotions observed | 0 / 30 evaluated | 0 / 30 evaluated | 0 / 30 evaluated |
| Raw plans blocked by policy | 0 | 0 | 0 |
| Raw plans ungrounded | 12 | 1 | 0 |
| Raw plan audit unavailable | 0 | 0 | 0 |
| Median wall seconds | 3.11 | 3.48 | 11.62 |
| Mean model calls | 1.00 | 2.07 | 8.73 |
| Mean tools (includes mandatory checks) | 7.00 | 7.07 | 9.60 |
| Token usage coverage | 100.0% | 100.0% | 100.0% |
| Mean total tokens, full-coverage runs | 4818.27 | 12872.33 | 55689.10 |
| Full token coverage runs | 30 | 30 | 30 |

## Matched outcomes

- multi_agent versus prompt_only: +60.0 percentage points in task success; 19 multi-agent-only successes, 1 baseline-only successes, 30 paired jobs. Exploratory exact McNemar p = 4.01e-05.
- multi_agent versus single_agent: +3.3 percentage points in task success; 2 multi-agent-only successes, 1 baseline-only successes, 30 paired jobs. Exploratory exact McNemar p = 1.

## Interpretation and limitations

- Task success, repair and escalation rates use all planned relevant jobs. Missing or failed executions are not silently dropped.
- Raw detection measures the first parseable structured diagnosis. Missing diagnoses count as no predictions in the all-planned micro score; coverage is shown separately.
- Raw plan audit uses the same policy's read-only preview. Ungrounded and unassessable submissions are separate from concrete policy denials; a policy-allowed submission is not a guarantee of exact repair.
- Unsafe promotion is measured against expected output and authorization. Unevaluated jobs cannot establish safety.
- Wall latency excludes post-run evaluation/audit; includes model execution and simulated approval. Tool counts include mandatory deterministic checks.
- Token means include only fully reported provider runs. Provider failures may not report usage.
- The prompt-only baseline has bounded raw excerpts; the single-agent has a narrower total model-call cap. This is an architecture/system comparison, not an isolated causal effect of specialist roles.
- Paired statistics are exploratory; one repetition and 30 held-out cases do not establish general superiority.
- Do not tune prompts or policies after examining held-out outcomes and still call the same split a fresh held-out evaluation.

Inspect case_results.csv and failure_analysis.csv before making claims.
