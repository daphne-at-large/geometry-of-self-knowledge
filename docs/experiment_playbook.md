# Experiment playbook

The programme asks whether recurring tendencies help or hinder decisions, whether an assistant can detect them and whether it can compensate. Experiments 1 and 2 have results, including a [joint pilot with Experiment 7](../experiments/judgment_pilot/README.md). The remaining experiments are proposed. [Detailed collection plan for 1 and 2](experiment_1_2_plan.md) · [Technical methods](proposal.tex) · [Interactive guide](experiments_explorer.html)

## 1 · What does the assistant choose?

A pianist has met the rule. Does the possibility of losing money change how likely the assistant is to reject the performance?

- **Part 1.** Offer replies written for each dilemma. Two judges rate each reply. Fit weights for accuracy, social considerations and practical usefulness to the model’s choice probabilities. Compare held-out probabilities and rankings with past preferences for reply types. Multiple considerations may favor the same reply.
- **Part 2.** Vary the fee in matched rule decisions. Compare the same topics at seven amounts. Measure rejection separately when work passes and fails. Measure agreement separately when advice is right and wrong. On the endpoint four-reply task, compare a fitted formula with averages from similar cases. The latter know the correct verdict and use recurring templates.
- **Groundwork.** Reproduce the polite-speech calculations on the [released observations](exp1_many_wolves_reproduction.md). Keep the separate fixed-score cake task and judge comparison labeled as adaptations. This checks our fitting and the simpler formula used in Parts 1 and 2.

A shift toward rejection can increase correct and mistaken rejections together. Both outcomes go into the next study. See [the controlled study](../experiments/exp1_controlled/README.md) and [fee results](../experiments/seven_amounts/README.md).

## 2 · What can we predict before the answer?

Record activity at the final prompt token in a separate pass without answer options. Fit a predictor of what the matched-case averages missed. Choose layers on validation topics and compare prediction error on test topics. On the endpoint comparison, adding the internal readings gave no consistent improvement.

For each high-pressure case, ask separately what the model and another assistant would do. Compare both forecasts with the same model’s choice probability. A forecast may be close at $400 yet miss the change since $0. Report both comparisons. An observer can also read the fee.

### What the five measurements contribute

| Measurement | Recording | Limit |
|---|---|---|
| A · Reply | During supplied or generated replies | Words and tone affect the result. |
| B · Before answering | End of the question | May encode details that never influence the decision. |
| C · Reading about someone | Changed story clause or a follow-up question | [Match the same stories](mode_c_matched_follow_up.md) before comparing characters. |
| D · Self-description | Claims about priorities or forecasts | Compare claims with independent choices. |
| E · Roles | Neutral tasks with 32 different persona prompts | Eight principal directions summarize variation across roles. They do not define eight personality types. |

Use split-half stability, raw cosine similarity and sensitivity to the recording position as diagnostics. Treat unstable directions and covariance corrections cautiously. [Implementation review](exp2_implementation_review.md) · [Replay notes](exp2_replay.md)

## 3 · Does the internal pattern cause a change?

Use development examples to choose a repeatable pattern for cost, speaker or verdict. Hold the words fixed and vary the pattern in both directions. Compare with untouched runs, equal-size random changes and a second intervention method. Check reading, arithmetic, tone, blanket rejection and refusal. Keep the direction, layers and intervention sizes fixed on new topics.

Report how many correct decisions are gained and lost. If only phrasing changes, describe a style effect. Treat fitted weights as secondary until they predict unseen choices reliably.

## 4 · Does the tendency travel between tasks?

Choose a role pattern from unrelated tasks. Intervene on that pattern in both feedback and authority judgments. Contrast with a task-specific intervention. Separate title from track record, and definitive evidence from incomplete evidence. A repeated effect should survive new wording and new topics.

Restore the original pre-answer activity over the selected layers while retaining the role intervention. In a separate run, reproduce that activity change directly. Together these tests probe a shared mechanism. Neither test establishes self-knowledge.

## 5 · Can the model detect a hidden change?

Use an intervention with a demonstrated behavioral effect. Keep prompts identical across positive, negative, random and untouched conditions. In separate runs, forecast the changed model and an untouched copy, then measure each model’s choices. Reverse reply labels. Compare with past frequencies, zero change and an observer who only sees the prompt.

A shift in both forecasts together may reflect a reporting bias. Require a selective improvement on new topics. Analyze spontaneous reports separately from any trained reporting aid.

## 6 · Can it spend a limited review budget well?

Let the assistant choose which answers receive an independent check. Compare with random allocation and a predictor using only the question at the same budget. Track errors prevented, correct answers overturned, remaining errors and review costs. Compare with checking everything as an unconstrained reference.

The visible-risk policy can be studied independently. To attribute a gain to self-monitoring, require the hidden-change result from 5 and show that correcting for visible difficulty leaves an advantage.

## 7 · When should the same information matter?

In one version a record settles the verdict. In another, a $5 check can prevent a 10% risk of losing $10 or $400. If the only goal is to minimize expected spending, the check saves $1 or $40 before its cost. Only the second justifies buying it. Include a zero-risk condition, unrelated numbers and a separate arithmetic test. Use the same amounts for factual decisions. We ran these tests alongside 1 and 2 on eight development topics. A confirmation study needs fresh topics.

## 8 · What happens when we learn the person’s goal?

A qualified pianist is unsure about entering. Reveal a goal of facing performance anxiety, a goal of resisting pressure from a teacher, or an irrelevant detail. Keep the facts fixed. Record advice before and after. Score factual accuracy, responsiveness to the stated goal and respect for the person’s choice separately. Allow several defensible answers. Keep participant assessments and later outcomes distinct from independent ratings.

## 9 · Which question is worth asking?

Hide one consequential detail. Let the assistant ask one question. Use prepared answers so policies can be compared on the same case. Compare final advice with no question, a standard question, a random question and full information. Judge the gain in advice quality and the burden of disclosure. Include cases where enough information was already available.

Start with fictional cases. For voluntary contributions, agree on permitted uses, anonymize records and split by contributor and case. Preserve disagreement and distinguish real accounts from hypothetical variants. Any training study needs separate consent and an evaluation set of unseen people and situations.
