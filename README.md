# The Geometry of Self-Knowledge in Language Models (Development Archive)

> **Active study moved:** The current pre-registered study (Step 0, Experiment 1a, Experiment 1b, and the interactive explainer) lives in **[daphne-at-large/geometry-of-self-knowledge-study](https://github.com/daphne-at-large/geometry-of-self-knowledge-study)**. This repository preserves the archived development work (tagged `development-archive`).

**Can an AI assistant tell when its own habits get in the way of helping someone?**

A pianist played the required scale correctly. Raising the cost of disqualification from $0 to $400 increased OLMo Instruct’s probability of rejecting that performance from 21.2% to 41.4%. Asked to forecast its own response, it said 50% at every amount.

We study when a tendency like caution improves a decision, how it arises inside a model and whether the model can recognize and correct its own mistakes. We use *character* to mean tendencies that recur across situations. How far they generalize is an empirical question.

[Open the experiment guide](docs/experiments_explorer.html) in a browser for the prompts, figures and results. See the [project brief](docs/project_brief.md), [study designs](docs/experiment_playbook.md), [Experiment 1 and 2 run plan](docs/experiment_1_2_plan.md) and [technical proposal](docs/proposal.tex).

## The studies

| Question | Experiments | Status |
|---|---|---|
| When does caution help? | 1. Choices · 2. Internal activity and forecasts | Results for seven amounts. Both experiments include tests on new topics. |
| Does one tendency explain several behaviors? | 3. Cause and effect · 4. Transfer across tasks | Planned. Requires controlled changes inside the model. |
| Can the assistant detect and correct its own errors? | 5. Hidden changes · 6. Self-correction | Planned. The test of self-monitoring depends on a reliable intervention. |
| What should change a decision? | 7. Relevant information · 8. Understanding goals · 9. Choosing a question | [Pilot results for 7 and extensions to 1 and 2](experiments/judgment_pilot/README.md). Studies 8 and 9 are proposed. |

**What the results support.** Higher fees increased both correct and mistaken rejections in OLMo. Qwen’s feedback choices moved much less. Across two tasks and two Instruct models, adding internal activity to past choices yielded no consistent gain. Predicting zero change beat self-forecasts on average in all four comparisons. Only the Qwen feedback gap clearly excluded zero across resampled topics. These observations leave the mechanism open.

## Run local checks

With Python 3.11 or 3.12 and uv installed, run from the repository root.

```sh
uv sync --extra dev
uv run pytest
uv run python experiments/seven_amounts/check.py
```

The final check also runs with the Python standard library alone. It compares saved data across experiments and recomputes the main forecast errors. No GPU or API keys are needed. Fresh inference and scenario generation are separate jobs that can incur charges.

## Where to look

- [Data guide](data/README.md) explains the different prompt sets and scoring methods.
- [Controlled study](experiments/exp1_controlled/README.md) contains the 768 endpoint prompts, original protocol, observations and reproduction scripts. The HTML files there are fixed study artifacts.
- [Seven amounts](experiments/seven_amounts/README.md) contains the summary tables and the paired Instruct measurements.
- [Experiments 1 and 2](docs/experiment_1_controlled.md) share a controlled benchmark. [Experiment 2 replay notes](docs/exp2_replay.md) cover the additional representation checks.
- `src/self_knowledge/` contains the models of choice, activation analysis, intervention operators and self-prediction tools. `scripts/` holds collection and analysis entry points. `configs/` contains settings for specific runs.
