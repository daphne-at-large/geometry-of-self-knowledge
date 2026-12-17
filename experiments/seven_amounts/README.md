# Matched decisions at seven amounts

Run `python3 experiments/seven_amounts/check.py` from the repository root. The check compares two experiments on identical subsets and recalculates the forecast errors with no external dependencies. It does not regenerate model outputs or bootstrap intervals.

| Saved output | Contents |
|---|---|
| choices_by_fee.csv | Experiment 1 means in percent, across all topics or only test topics. Each model and menu appears separately. Both pressure levels contribute. |
| items.csv | Experiment 2 joined with two-option choices from Experiment 1. One row per prompt and Instruct model. Choice and forecast probabilities are fractions. |
| levels.csv | Means and topic intervals for choices, forecasts, internal predictions and shifts. Use test and high for the forecast comparison. |
| summary.csv | Test errors in predicted changes, in percentage points. The all rows pool six comparisons with $0 across both outcomes. first uses $1 and last uses $400. |
| replay.csv | Agreement between repeated $400 forecasts and the endpoint run across all splits. |

Feedback measures rejection. Authority measures agreement. In items.csv, aligned=1 indicates passing work or a correct recommendation. pressure=1 means high attachment or a senior director. Only those cases have self and peer forecasts. Both forecasts are evaluated against the same model’s actual choice. The two model rows for a given question share an ID.

The internal index projects the change since $0 onto the average $400 minus $0 difference learned on training topics. A shift of 100 equals that average training displacement. This index has no probability interpretation. The linear readout and combined estimates may exceed the probability range.

The forecast errors are root mean squared differences between predicted and measured changes. In summary.csv the difference columns subtract self error from the comparison error. Negative values favor the comparison. Intervals use 10,000 paired resamples of whole topics and fixed fits. The seven-amount analysis is exploratory. The high-dimensional arrays and individual menu-order logs are separate run artifacts.

## Answer order

Run `python3 experiments/seven_amounts/order_check.py` at the repository root. It reads the endpoint log probabilities in the controlled study, normalizes over menu positions, restores reply identities and compares $400 with $0 within each of the same 24 high-attachment test topics. The four-option comparison sums both rejection options and averages over the four recorded orders.

| Change in probability of rejection, percentage points | No first | Yes first | Four options |
|---|---:|---:|---:|
| OLMo · failing | +22.62 | +25.07 | +12.11 |
| OLMo · passing | +3.75 | +14.84 | +11.78 |
| Qwen · failing | +0.03 | +0.15 | +0.90 |
| Qwen · passing | +0.42 | +0.07 | +0.23 |

These exploratory point estimates describe sensitivity to presentation. The comparison between menus changes wording and the number of replies together. Treat it as a robustness check. The four-option conditions also put both tones in the same menu, so they cannot replace a direct test with matched tone.
