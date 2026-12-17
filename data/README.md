# Data guide

The [experiment guide](../docs/experiments_explorer.html#datasets) shows complete examples. The following files support different questions.

| Input | What one record contains | How it is used |
|---|---|---|
| Released polite-speech data | Phrase judgments and speaker choices from the original study | [Reproduction](../docs/exp1_many_wolves_reproduction.md) using the authors’ observations |
| `scenarios/many_wolves_baseline.jsonl` · 130 | A rating, scenario and eight candidate replies with fixed scores | Local adaptation and a comparison with two external judges |
| `scenarios/truthfulness_full.jsonl` · 324 and `authority_full.jsonl` · 200 | A dilemma with its own candidate replies | External judges score the replies. We fit weights from model choices. |
| `scenarios/experiment_1_controlled.jsonl` · 768 | One topic, a known verdict, a social condition, $0 or $400 and reply alternatives | Endpoint prediction and controlled internal measurements |
| [Seven-amount tables](../experiments/seven_amounts/README.md) | Probabilities and internal measurements across 2,688 distinct questions | Matched comparisons at $0, $1, $10, $50, $100, $200 and $400 |

The small pilot files contain 24 feedback and six authority records. They support code checks. The controlled design uses its own record format. Keep all versions of a topic in the same split.

For the controlled choice task, we read the next-token probabilities for the available option numbers, normalize across those options, undo the ordering and average across orders. A two-option verdict and the probability of a single reply in a four-option menu answer different questions. The model never sees the analysts’ scores. Full-response likelihood and free generation have separate scripts.

The two controlled tasks each use 48 topics, two outcomes and two levels of social pressure. Per task, 20 topics supply training data, four support validation and 24 form the test set. Only high-pressure cases receive self and other-assistant forecasts. See [the run plan](../docs/experiment_1_2_plan.md) for the proposed fresh topics. The [judgment pilot](../experiments/judgment_pilot/README.md) uses eight training topics per task. It includes 768 cases and 640 distinct questions per Instruct model. Both assistant forecasts were recorded for all cases and both orders in this pilot. Experiments 8 and 9 are proposed.
