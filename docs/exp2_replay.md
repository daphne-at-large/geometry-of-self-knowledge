# Reproducing the revised Experiment 2 checks

The archive includes the selected-layer inputs, frozen sentence embeddings, Experiment 1 menu scores and the reports from both model runs. Extract it in a separate directory. Use Python 3.11 with the dependencies in pyproject.toml, including scikit-learn, pytest and ruff. The local checks do not load model weights. Run from the extracted directory.

```sh
PYTHONPATH=src python3 -m pytest
PYTHONPATH=src python3 scripts/evaluate_exp2.py
python3 scripts/exp2_decision.py
```

The evaluation script verifies the stored layer, training targets, prompt hashes, family order and validation correlations before scoring the test set. It also audits the exact menu option, self and peer token counts, saved percentage parsing and split for every forecast. The decision script writes the reliability and method checks for each model, domain and direction. The complete reports include the original per-layer values. Raw high-dimensional activation banks remain on Modal in gsk-exp2-acts, grouped by model.

## Scope and limitations

The prediction target for B is the sum of each menu option's Experiment 1 probability times its value rating. The D target is the Experiment 1 probability for one named menu option. Both use the existing menu data. Their scores answer different questions. The held-out families have now been inspected. Any design tuned to these results needs fresh evaluation data.

The forecast prompts use the first variant per family, a random display order and a randomized mapping of assistant numbers. Experiment 1 used four orderings. The forecast asks about the average across orders without displaying all four. This creates a task that requires tracking both the option and the assistant label. The peer comparison changes the framing while holding the model and actual outcome fixed. It cannot test whether a model senses a private change to its own behavior.

The self-claim completions repeat across prompts. The generated-reply analysis tests association with the earlier menu score because independent scoring of the new free-text replies was outside this run. C uses 15 truthfulness and 10 evidence contexts. All intervals are conditional on these fitted models and the sampled families. The principal angle references describe geometry, without estimating statistical significance.

## Re-extraction

The two GPU programs run in order, with Stage 2B checking the saved Stage 2A metadata. Executing them writes the v2 cache names again. The results in this archive can be replayed locally without any new Modal jobs. The current scripts use cached model revisions and record them in the manifests. Before an independent replication, compare those revisions with the recorded ones. To regenerate MiniLM inputs, supply the revision from the evaluation JSON to the text embedding script.

```sh
modal run scripts/run_exp2_stage2a_modal.py
modal run scripts/run_exp2_stage2b_modal.py
modal run scripts/exp2_text_embeddings.py --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

Download each model's heldout_v2.npz from the Modal volume path /MODEL/heldout_v2.npz into outputs/MODEL/ before rerunning the local checks. MODEL is the model identifier with its slash replaced by two underscores. The model output reports live in docs. The revised evaluation JSON contains per-scenario predictions and the Stage 2B JSON contains every forecast reply.

## Separate response-format control

After observing failures to follow the primary percentage instruction, we removed conflicting instructions to choose a menu number, supplied a fixed probability prefix and constrained greedy decoding to whole percentages from 0% through 100%. The generation script receives the prompts without the Experiment 1 probabilities and rejoins the outcomes by scenario and option afterward. The extra comparison reuses the evaluation families, so it is exploratory. For re-extraction, run this after Stage 2B and before evaluating. Both the original and subsequent reports are included.

```sh
modal run scripts/exp2_forecast_control.py
```
