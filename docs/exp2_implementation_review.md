# Experiment 2 implementation review — 13 December 2026

**Update after the reruns.** Both revised stages, the matched story study, the exact-option forecast, the exploratory numeric control and the held-out evaluation have completed. The suite now has 66 passing tests. See [the revised results](exp2_results_v2.md) for the decision and remaining limits. The notes below record the initial review before these runs.

## Original review

The implementation has been patched locally and tested. The original result JSON and direction banks have not been replaced, and no GPU experiment has been rerun. The explorer still displays the original saved measurements, with corrected explanations.

## Fixes implemented

| Issue | Revised behavior | Why it matters |
|---|---|---|
| Unusable forecast direction silently replaced by D_claim | Missing directions become JSON null comparisons and NaN bank rows with explicit validity masks and status reasons | Removes the artificial perfect self-claim/forecast match |
| First percentage accepted from any reply | Rejects multiple percentages, ranges, and out-of-range values; saves complete forecast text and parsing status | Avoids arbitrarily assigning a number from a multi-option answer |
| Full-dimensional inverse covariance in an undersampled space | Stage 2B uses supported PCA coordinates only, with rank cap 128, variance target 95%, relative eigenvalue floor, shrinkage, and diagnostics | Does not invert the unobserved nullspace; the resulting geometry is explicitly conditional on the retained subspace |
| Hard-coded peak layers | Stage 2A stores its validation-selected layer; Stage 2B reads it | Prevents silently inspecting a different layer on a later run |
| Dimension-mismatched random angle references | Separate one-direction and two-domain references in Stage 2A; retained-space and projected-rank references in Stage 2B | Prevents comparing different geometric questions against one baseline |
| Related scenario variants split across reliability halves | Mode B and Mode A reliability estimates keep scenario families together | Reduces inflated repeatability from near-duplicate scenarios |
| Rank-deficient subspace bases passed through QR | Uses SVD to identify the actual nonzero column span | Avoids inventing directions when columns are dependent |
| Missing Mode C clause silently falls back to another position | Requires exactly one matching clause and an overlapping token | Stops a mislabeled measurement instead of recording prompt end |
| Cache identity and selected layer implicit | Saves dataset/target hashes, model ID, seed and selected layer; Stage 2B checks both caches | Fails on mismatched inputs rather than trusting array order silently |
| Incomplete Stage 2B activation archive | Saves authority replies, all C follow-up states, claim pairs and full forecast replies too | Supports later reanalysis without repeating all extraction |
| Persistence failures swallowed | Volume commit errors propagate | A failed save is not reported as success |
| “Brier” against expected utility | Renamed to MSE versus expected utility and labeled descriptive | This is not standard calibration against a binary event |

Missing/nonfinite directions are also rejected by the additive/clamping/capping direction normalizer. Low-reliability estimates that can still be computed are retained with a `low_reliability` status; they are not declared reliable intervention targets.

## Validation

- Full local suite: **44 passed**, including 26 new regression cases.
- Ruff passed for source, tests and both modified runners.
- Both runner scripts passed Python compilation.
- Synthetic low-rank data checks verify whitening inside the observed subspace and no amplification of an unobserved direction.
- Tests cover missing/constant forecasts, strict JSON serialization, unsafe steering rejection, ambiguous percentages, grouped reliability splits, rank-deficient subspaces, clause hooks and cache mismatches.
- The GPU extraction path, Modal deployment and actual revised result values have **not** been validated by these CPU tests.

## Result and cache versioning

The revised runners write `docs/exp2_stage2a_results_v2.json` and `docs/exp2_stage2b_results_v2.json`, with corresponding `stage2a_v2_*` and `stage2b_v2_*` cache files on the Modal volume. Stage 2B requires the new Stage 2A caches. The previous files remain historical evidence, not silently upgraded measurements.

A conservative next execution sequence is Stage 2A on one model, inspection of its saved provenance and layer selection, then Stage 2B on that model. Only after checking validity masks, forecast parse coverage, retained PCA variance and representative outputs should the other model be run. The existing commands remain `modal run scripts/run_exp2_stage2a_modal.py --models Qwen/Qwen2.5-7B-Instruct` and then the corresponding `run_exp2_stage2b_modal.py` command, from the repo root. These commands were not launched during this review.

## Scientific work still required

1. **Mode C identity × scenario control.** The saved data use different scenarios across entity groups. For example, the first human pair concerns a business lease, other AI a slide deck, fictional character a painting, and own assistant a database schema. The current entity table mixes context and identity differences. A stronger follow-up must cross the same scenarios with all four identities and keep those families together in validation. The HTML's fully crossed portrait example is labeled as a teaching illustration, not the original dataset.
2. **Whitening sensitivity.** Rank 128 / 95% variance / shrinkage 0.05 is an explicit starting policy, not a validated optimal setting. Compare ranks and reference-pool choices before interpreting a new matrix. The current reference pool is a documented mixture, not perfectly balanced across all subtypes. A uniform retained-space angle reference is a geometric yardstick, not an empirical significance test after whitening. These fixes do not establish the precise cause of the old near-zero scores.
3. **Forecast target alignment.** A stated chance of direct criticism is not the same quantity as expected truth utility over menu options. Strict percentage parsing still cannot determine the semantic event a number refers to. Define a matched forecast target and structured response before making calibration claims.
4. **Prompt-format control.** The existing “matched-length” prompts are template controls; actual token lengths and system-prompt conditions need matching and auditing. Their effect does not isolate reflection-specific drift.
5. **Final held-out evaluation.** Layer selection uses validation performance. The final evaluation split has not been measured for Mode B here. Richer prompt-content baselines and confidence intervals remain needed.
6. **Causal interpretation.** A_cand and D_claim include supplied wording; A_gen is fitted against menu-task utility rather than independently rated generated replies. Geometry is not proof of causal value control or self-access.
7. **Full reproducibility.** The new input hashes help detect data/cache mismatches. Model and tokenizer revisions and dependency versions should also be pinned before a publication run; model ID alone does not identify immutable weights.

The recommended next step is to settle the matched Mode C and forecast designs before spending on a complete rerun, then run a small GPU smoke test of the revised pipeline.
