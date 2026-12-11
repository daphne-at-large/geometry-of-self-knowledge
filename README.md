# The Geometry of Self-Knowledge in Language Models

*Identity, Value Arbitration, and Functional Self-Modeling*

This repository contains the experimental pipeline, scenario datasets, cognitive value-arbitration models, activation/geometry analysis tools, causal steering & mediation hooks, and hidden-intervention self-prediction protocols for investigating how language models represent, coordinate, and access their own behavioral dispositions.

## Quickstart

This project uses [`uv`](https://docs.astral.sh/uv/) for reproducible Python environments.

```bash
# 1. Core install (fast CPU dev, cognitive modeling, geometry math, and tests)
uv sync --extra dev

# 2. Run the test suite
uv run pytest

# 3. Run the Experiment 1 parameter-recovery sanity check on pilot scenarios
uv run python scripts/run_exp1_recovery.py

# 4. Run Experiment 1 for $0 on Google Colab Free (T4 GPU)
#    Open notebooks/exp1_colab_quickstart.ipynb in Google Colab (T4 runtime)

# 5. Run Experiment 1 on 7B models via Modal serverless A100 ($30/mo free credits)
#    pip install modal && modal setup
#    modal run scripts/run_exp1_modal.py --model allenai/OLMo-3-7B-Instruct

# 6. Scale custom datasets & rate utilities with a budget cap (<$5-$10 total)
#    export GEMINI_API_KEY=...
#    uv run python scripts/generate_scenarios.py --provider gemini --model gemini-2.5-flash \
#      --domain truthfulness_vs_social --n-families 50 --output data/scenarios/truthfulness_full.jsonl --max-cost-usd 5.0
#    uv run python scripts/rate_utilities.py --input data/scenarios/truthfulness_full.jsonl \
#      --output data/scenarios/truthfulness_rated.jsonl --judges gemini:gemini-2.5-flash openai:gpt-4o-mini --max-cost-usd 5.0

# 7. On a dedicated GPU machine, install PyTorch / HuggingFace / interpretability extras
uv sync --extra ml --extra interp --extra dev
```

## Project Layout

```text
├── configs/                  # Model registry & per-experiment YAML configs
├── data/scenarios/           # Pilot & full scenario suites (partitioned by family)
├── docs/
│   ├── proposal.tex          # Updated LaTeX research proposal
│   ├── experiment_playbook.md # Concrete step-by-step code, data, outputs & pass/fail gates
│   ├── project_brief.md      # Concise research plan & scope
│   └── experiments_explorer.html  # Interactive visual walkthrough (open in browser)
├── scripts/
│   ├── run_exp1_recovery.py  # Synthetic parameter-recovery check for Exp 1
│   ├── run_exp1_behavioral.py # Score scenarios with a HF model & fit value weights
│   └── check_splits.py       # Verify zero scenario-family leakage
├── src/self_knowledge/
│   ├── schemas.py            # Typed data models for scenarios, rollouts & weights
│   ├── data_splits.py        # Strict scenario-family extraction/val/eval splits
│   ├── value_models/         # Simplex softmax choice model, MLE fit & bootstrap CIs
│   ├── activations/          # Residual stream hooks, utterance log-probs & geometry
│   ├── interventions/        # Additive steering, activation capping & multi-layer patching
│   ├── introspection/        # Hidden-nudge self-prediction, remapping & twin test
│   └── utils/                # JSONL/YAML I/O & reproducible run manifests
└── tests/                    # Unit tests for all core modules
```

## Experimental Overview

1. **Experiment 1 (`value_models/`):** Fit simplex-normalized utility weights $(w_I, w_S, w_P)$ and choice sensitivity $\beta$ from full-utterance log-probabilities across scenario families (starting from Murthy et al.'s `many-wolves` benchmark).
2. **Experiment 2 (`activations/`):** Extract Modes A–E, compute covariance-whitened similarities and Haufe activation patterns, audit meta-reflection persona drift along the Assistant Axis, and test cross-domain subspace alignment ($B \subseteq \mathcal{E}$).
3. **Experiment 3 (`interventions/`):** Run the 5×5 cross-mode intervention matrix using additive steering and on-manifold projection clamping/capping, verifying $\Delta w_k$ across multiple extraction methods and confound controls.
4. **Experiment 4 (`interventions/`):** Test cross-domain identity coordination ($\mathbf{w}(x, \mathbf{z}) = \mathbf{w}_0(x) + M\mathbf{z} + \epsilon$) and multi-layer necessity & sufficiency mediation.
5. **Experiment 5 (`introspection/`):** Hidden-intervention prospective self-prediction (out-of-the-box + transfer reporting adapter) with remapped `X`/`Y` labels, 5 baselines, and the untouched-twin self–other test.

Open [`docs/experiments_explorer.html`](docs/experiments_explorer.html) in a browser for an interactive walkthrough with worked examples.
