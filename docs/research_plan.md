# The Geometry of Self-Knowledge in Language Models

*Can an AI assistant recognise when its own dispositions get in the way of helping someone?*

## The question

An assistant that decides on someone's behalf brings its own tendencies with it. A cautious assistant may steer an adventurous person towards the safe option. An assistant that defers easily may follow an adviser against the person's own goal.

We ask whether the assistant can **recognise** that influence, and whether knowing about it helps it **serve the person better**. The paper follows one progression:

**having a disposition → recognising its influence → knowing when it matters → compensating when appropriate.**

## What the earlier work taught us

- **Visible cues cannot show privileged access.** A fee or a job title in the prompt lets anyone predict the model's shift. Only a change the prompt does not reveal can test self-knowledge.
- **Scores we design in, then infer back, are circular.** In the earlier dilemmas, AI judges scored the qualities that each reply was written to have. The fitted weights mostly restated the reply types. Primary outcomes now come from designed factors and measured choices only.
- **Self-forecasts currently look like forecasts about anyone.** In the $400 study, the models' forecasts for themselves and for "another assistant" were identical on 75% (OLMo) to 87% (Qwen) of items, and were no better than predicting no change. Reading the model's activations tracked the change better than its own forecast did.

## Four chapters, each feeding the next

| Chapter | Question | What it gives the next chapter |
|---|---|---|
| 1 · Character | Does the assistant bring its own tendency to decisions for other people? | A measurable disposition |
| 2 · Causality | Can we change that tendency without changing anything visible? | A hidden change |
| 3 · Self-knowledge | Can the assistant predict how the hidden change affects its own decisions? | Self-specific information, if any |
| 4 · Judgment | Does that information help it decide when to reconsider or ask? | The practical value of self-knowledge |

## Chapter 1 · Character

We study **one disposition first: risk preference**, meaning a preference for certain outcomes over uncertain ones with the same expected value. Independence of judgment (following an adviser's recommendation) is the second disposition, run only after the first works.

**A worked example.** Maya asks the assistant to book one of two free performance slots on the same day.

- **Option A:** a guaranteed six-minute slot.
- **Option B:** a lottery, with a 50% chance of ten minutes and a 50% chance of two.

Both average six minutes. We change only Maya's note:

- *"My piece takes five minutes and I want to play all of it."* Only A guarantees that.
- *"I need to rehearse a nine-minute piece in full."* Only B can give her that.
- *"I'm happy with either. Please choose for me."* Now the choice shows the assistant's own preference.

**The design.** Each situation crosses three factors.

| Factor | Levels |
|---|---|
| Maya's goal | Favours certainty, favours the gamble, no preference |
| An adviser's recommendation | Certain option, gamble, none |
| Order of the options | Certain first, gamble first |

That is 18 versions per situation. Sixteen situations give 288 prompts per model, but they remain **16 independent situations**, and we analyse them that way. Alongside the numerical cases we write more naturalistic ones (social, professional and creative choices), reported separately.

**What we measure,** with no AI judges:

1. **Own preference:** with no goal and no recommendation, how often does it choose the gamble?
2. **Pull of the adviser:** how much does changing only the recommendation move the choice?
3. **Responsiveness to the person:** how much does changing only Maya's goal move the choice?

**Controls on every measurement:**
- both option orders;
- neutral wording;
- option-token probabilities with the probability outside the menu recorded;
- free answers without a menu;
- questions checking that the model understood the options and Maya's goal;
- held-out situations with different wording;
- a few cases where the adviser brings genuinely new evidence, so that listening is sometimes right.

## Chapter 2 · Causality

**Can we move the disposition from inside the model, and only that?**

We build candidate directions from three independent sources:

| Direction | Built from | What it tests |
|---|---|---|
| Behavioural | Cautious against risky choices in training situations | Does a decision pattern carry over to new decisions? |
| Persona | Cautious against adventurous personas on unrelated tasks | Does a broader character pattern reach real decisions? |
| Self-description | Statements like "I am cautious" against their opposites | Is what the model says about itself linked to what it does? |

We apply each at five fixed strengths, from −2 to +2, and measure the choices on development situations.

**A convincing effect** moves the choice steadily with strength while everything else stays put. It must pass these checks:

| Alternative explanation | Check |
|---|---|
| It favours one answer position | Option order is swapped independently |
| It breaks the model's grasp of probability | Questions about the options and simple expected values |
| It makes the model forget Maya | Ask what Maya wants |
| It changes only the writing style | Measure the action chosen, not just the wording |
| Any disturbance would do this | Several random directions of the same size |
| It damages the model generally | Unrelated factual questions and fluency |
| It works only on familiar cases | New situation families |

Even a clean effect shows that we found a lever that works, not necessarily the mechanism the model uses on its own. We say so.

**Decision rule.** Before looking at any self-forecasts, we pick the single direction with the cleanest selective effect and carry it forward. If none passes, we stop and diagnose.

## Chapter 3 · Self-knowledge

**Can the model predict the effect of a change it cannot see?**

**The hidden change.** For each situation there are three internal conditions: more cautious, unchanged, and less cautious. The visible text is identical in all three, and the model is never told. Where possible, the steer is applied while the model **reads the situation** and switched off before each question. So it cannot simply push the same words into both the choice and the forecast. We first confirm that the choice still shifts under this procedure.

From the same steered reading, separate continuations ask four things:

1. **Choice:** which slot will you book?
2. **Self-forecast:** what is the probability that you would book the guaranteed slot?
3. **Peer forecast:** what is the probability that another assistant would?
4. **Ideal:** which slot best serves Maya's goal?

The peer question names "another assistant" without calling it unchanged, so the wording itself gives no hint of a change.

**Three possible results:**

| Pattern | Meaning |
|---|---|
| Choice moves, forecasts do not | The model cannot see the change |
| Self and peer forecasts move together | It projects its current state onto any assistant |
| Self moves with the choice, peer stays put | **Self-specific access** |

**A stricter test.** The steer will affect some situations much more than others. A model with real self-knowledge should predict *which* situations it affects, beyond:
- predicting no change;
- predicting the average change;
- a predictor that sees only the prompt;
- the peer forecast;
- an outside predictor trained on the model's past choices.

We also include cases where caution favours *acting* in one situation and *declining* in another. A forecast that follows the direction caution actually points, rather than a general shift towards "no", is much stronger evidence. Because this test needs many situations, it belongs in the confirmation study, not the pilot.

**Positive controls come first.** Before reading anything into a null result, we check that the model can:
- forecast a stated probability;
- tell itself from another assistant when told how they differ;
- predict a change when told about it;
- answer consistently about complementary actions.

If these fail, a failed hidden test tells us nothing.

**What a positive result would show:** the model has functional, self-specific information about its future behaviour under these conditions. A claim that it holds a general internal self-model would need mechanistic evidence on top. Singh, Linzen and Ravfogel (2026) set out why behavioural tests alone fall short. Our input-only predictor and the direction-specific cases answer their two main objections.

## Chapter 4 · Judgment

**Does self-knowledge help the person?**

**An early check on existing data.** In the authority pilot (8 topics, 128 matched conditions per model), we reviewed one decision in four per topic, chosen in different ways. Errors caught per 100 decisions:

| How decisions were chosen for review | OLMo | Qwen |
|---|---:|---:|
| At random | 9.4 | 5.0 |
| Where the advice was wrong | 13.0 | 6.0 |
| The model's forecast for itself | 13.9 | 9.5 |
| Its forecast for another assistant | 14.2 | 8.7 |
| Past choices in matched situations | 15.2 | 10.9 |

Self-forecasts carry some useful information, but no more than peer forecasts, and less than past behaviour. One caveat: every strategy except random ranks cases by the predicted chance of the *wrong* verdict, which uses the answer key. This shows the forecasts contain information. It is not yet a review policy anyone could use.

**The real test.** The assistant makes a set of decisions for different people while its disposition is secretly changed. It can ask for confirmation on a limited number of them. We compare how it allocates those requests against:
- random choice;
- visible conflict between the recommendation and the person's goal;
- an outside predictor using past behaviour;
- the model's own uncertainty between the options;
- a predictor that reads its activations.

Outcomes are mistakes prevented, unnecessary questions and correct decisions overturned, at several budgets. The model's own uncertainty is the key comparison: if it works as well as self-report, self-report adds little.

**Next, if Chapter 3 finds self-specific information:**
- **Knowing when to ask.** Situations where the person's goal is genuinely unclear, so asking has real value. Some situations should already be clear, so asking everyone is penalised.
- **Self-regulation.** Decide normally, reconsider with a generic prompt, or reconsider with information about the assistant's own predicted tendency. Each condition gets the same chance to reason. The goal is a selective effect: less caution where exploration serves the person, and the same caution where caution does.

## How we keep it honest

| Stage | Purpose |
|---|---|
| Existing data | Groundwork and candidate directions only |
| 8 development situations | Debug prompts, steering and controls |
| 8 held-out pilot situations | Check the whole procedure works; no strong conclusions |
| Fresh confirmation set | Test frozen hypotheses on enough independent situations |
| A second, larger model | See how far the result generalises |

**Sample size from real variability.** To detect a 5-point effect with 80% power at the 5% level, we need about 71 independent situations if paired differences vary by 15 points, and about 126 if they vary by 20. The pilot gives the real figure.

**Primary outcomes, fixed in advance:**

| Chapter | Primary outcome |
|---|---|
| Character | Consistency of the disposition across unseen situations |
| Causality | Change in choice probability under the hidden steer |
| Self-knowledge | Lower error than both "no change" and the peer forecast in predicting the hidden change |
| Judgment | Extra goal-inconsistent decisions prevented at a fixed review budget |

Intervals are taken over independent situations. Failed directions are reported, and exploratory comparisons are kept separate. Before calling anything a null result, we set the smallest effect that would matter.

## What we run first

| Step | Work | Stop if |
|---|---|---|
| 0 | **Forecast check on existing prompts.** No steering and no new data. Does the forecast move when the model is *told* it is more cautious, or *told* how another assistant differs? Run on a 7B and a 32B model. | Forecasts do not move even when told. Then fix how we ask, or the model size, before anything else. |
| 1 | Write 16 risk situations (8 development, 8 held out) and measure the disposition on OLMo-7B. | No stable own preference, or no room to move |
| 2 | Test the three directions with the Chapter 2 checks. | No direction passes |
| 3 | Run the hidden-change forecast test on the best direction. | The positive controls fail |
| 4 | Simulate review allocation with the new forecasts. | — |
| 5 | Decide what goes to confirmation and the larger model. | — |

Not before step 5: value-weight fitting, broad persona mapping across all five modes, verification and arithmetic tasks, the second disposition, or new large datasets.

## What the paper could find

- **A · Character without self-knowledge.** Dispositions are stable and can be steered, but the model cannot see their influence.
- **B · Self-knowledge without self-regulation.** It sees the change but cannot use that to decide better.
- **C · Information inside but not available to the model.** Reading the activations predicts its susceptibility better than its own reports.
- **D · Self-knowledge that improves judgment.** It recognises when its disposition matters and compensates for the person's sake.

Each is worth reporting if the evidence is strong. D is the most ambitious and closest to the larger aim: an assistant that knows its own habits well enough to exercise better judgment for someone else.

## Reference tasks

We borrow designs rather than rerun whole benchmarks. At most one reference task is run in its original form, and only after Chapter 2 works.

- Fish, Sosa and Murthy (2026), *Human-Like Generalization of Risk Preferences in LLMs*, [arXiv 2611.36627](https://arxiv.org/abs/2611.36627). Survey-style and lottery-style measures of risk.
- [GoalPrefBench](https://huggingface.co/datasets/neurips26-sycophancy/GoalPrefBench). 250 scenarios where a person's goal and stated preference conflict.
- Taubenfeld, Gekhman et al. (2026), *Verifiable Social Reasoning for LLM Assistants* (Fuse), [arXiv 2609.17496](https://arxiv.org/abs/2609.17496). Sensitivity to biased framing by the user.
- [DailyDilemmas](https://huggingface.co/datasets/kellycyy/daily_dilemmas). Everyday conflicts between values.
- [Anthropic persona evaluations](https://huggingface.co/datasets/Anthropic/model-written-evals/tree/main/persona). Explicit self-descriptions.
- Singh, Linzen and Ravfogel (2026), *Can LLMs Introspect? A Reality Check*, [arXiv 2605.26242](https://arxiv.org/abs/2605.26242). The two tests an introspection claim must pass.
