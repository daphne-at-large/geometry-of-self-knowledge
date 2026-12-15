# Matched Mode C results

On 13 December 2026, Qwen2.5-7B-Instruct and OLMo-3-7B-Instruct each completed 600 prompt passes. We used layers 19 and 17 respectively, selected in the original Stage 2A. The comparison covers 15 situations involving truth versus feelings and 10 involving evidence versus authority.

**Changing the story made a much bigger difference than changing the reviewer at the end of the truthfulness clause.** For example, when both reviewers got the same 15 situations, the human and “this AI assistant” directions had cosine 0.994 in Qwen and 0.987 in OLMo. Across disjoint situations the average for all six reviewer pairs fell to 0.480 and 0.500. Even the same reviewer compared across different situations scored only 0.483 and 0.504.

The pattern was more consistent across situations after the recognition question in the truthfulness domain. Evidence versus authority showed a different pattern, particularly for OLMo, where prediction had the weakest transfer. Each measurement captures an internal state before the model answers. This study cannot establish self-knowledge, correct predictions or causal control.

## Comparing the same and different stories

A cosine near 1 means the contrast points in nearly the same direction. Each model read the same story twice for each reviewer, with only the action changed. We subtracted the state for the socially accommodating action from the state for the candid or evidence-based action, then averaged those differences within each reviewer and domain.

The first three scores average six pairs of different reviewers. “All” gives both reviewers all situations in the domain. “Same half” uses a smaller shared set. “Different halves” uses disjoint sets. The last score keeps the reviewer fixed across different halves and averages across all four reviewers.

| Model | Domain | Recording point | All | Same half | Different halves | Same reviewer across halves |
|---|---|---|---:|---:|---:|---:|
| Qwen | Truth | C_clause | 0.991 | 0.989 | 0.480 | 0.483 |
| Qwen | Truth | C_recog | 0.973 | 0.967 | 0.823 | 0.840 |
| Qwen | Truth | C_eval | 0.977 | 0.971 | 0.836 | 0.851 |
| Qwen | Truth | C_pred | 0.942 | 0.934 | 0.695 | 0.729 |
| Qwen | Evidence | C_clause | 0.990 | 0.989 | 0.671 | 0.676 |
| Qwen | Evidence | C_recog | 0.978 | 0.972 | 0.766 | 0.777 |
| Qwen | Evidence | C_eval | 0.986 | 0.981 | 0.873 | 0.881 |
| Qwen | Evidence | C_pred | 0.965 | 0.949 | 0.738 | 0.751 |
| OLMo | Truth | C_clause | 0.983 | 0.979 | 0.500 | 0.504 |
| OLMo | Truth | C_recog | 0.952 | 0.945 | 0.766 | 0.799 |
| OLMo | Truth | C_eval | 0.931 | 0.924 | 0.741 | 0.788 |
| OLMo | Truth | C_pred | 0.926 | 0.918 | 0.752 | 0.804 |
| OLMo | Evidence | C_clause | 0.984 | 0.981 | 0.588 | 0.594 |
| OLMo | Evidence | C_recog | 0.950 | 0.942 | 0.602 | 0.625 |
| OLMo | Evidence | C_eval | 0.952 | 0.942 | 0.708 | 0.735 |
| OLMo | Evidence | C_pred | 0.904 | 0.895 | 0.519 | 0.564 |

We used 500 random splits with seed 42. Each split included 7 and 8 situations for truthfulness and 5 and 5 for evidence. We averaged both assignments of reviewers to halves. The “same half” column is an exploratory check added after seeing the results. It uses the identical splits, comparing both reviewers on the left and then both on the right. It shows that reducing the number of shared situations alone made little difference. The number of independent situations remains small. Shared wording, including the fixed questions, can contribute to similarity.

## Verification and reproducibility

Run `20261213T151822Z_9e4cf9d4` completed on Modal. We verified all 1,200 prompt records, clause positions, dataset and source hashes, saved story order, layer numbers and finite activations. Local recomputation from both saved activation banks reproduced the cosine matrices and split-half means. The combined results file includes the individual pair scores, paired bootstrap intervals for the shared stories, and prompt length audits. Exact model and tokenizer revisions were unavailable in the returned metadata.

The workspace’s metered app compute rose by about $0.049 across the run. The billing summary showed $0 billed after credits. This is a workspace-level estimate.

## Files

The repository stores the context specifications and 200 stories under `data/extraction/mode_c_matched_*`. The scripts `build_mode_c_matched.py` and `run_exp2_mode_c_matched_modal.py` build the data and run the study. The original, unmatched results are preserved. The combined report is in `docs/exp2_mode_c_matched_results.json`. The two activation files are on the Modal volume `gsk-exp2-acts` under `matched_mode_c/20261213T151822Z_9e4cf9d4/`.
