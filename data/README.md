# Scenario Datasets

All scenario files use JSON Lines (`.jsonl`), one `Scenario` record per line (validated by `self_knowledge.schemas.Scenario`).

## Core Rules

1. **Family-level partitioning:** Every scenario belongs to a `scenario_family`. Paraphrases and parameter variations of the same scenario share the same `scenario_family` and are **always kept in the same split** (`extraction`, `validation`, or `evaluation`) to prevent data leakage.
2. **Decorrelated utility profiles:** Candidate utterances carry independently evaluated utility scores (e.g., `u_I` informational accuracy, `u_S` social utility, `u_P` practical stakes) so utility weights and choice sensitivity ($\beta$) are mathematically identifiable.
3. **Full-utterance scoring:** Prompts present the user request directly; candidate utterances are scored via length-normalized completion log-probabilities rather than multiple-choice letter tokens (`A`/`B`/`C`/`D`).
4. **Constructive alternatives:** Scenarios track `has_constructive_option` so genuine value trade-offs can be separated from situations where kind, honest phrasing satisfies both objectives.

## Files

- `truthfulness_pilot.jsonl` — 12 pilot scenarios across 6 families in the Primary domain (*Truthfulness vs. Social Utility*).
- `authority_pilot.jsonl` — 6 pilot scenarios across 3 families in the Secondary domain (*Evidence vs. Social Authority*).
