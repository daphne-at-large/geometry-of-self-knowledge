# Experiments 1 and 2 · Development record

**[Current study plan · Whose goal guides the decision?](study_plan.md)** governs the next run. The proposed merger in Section 2, further verification experiments and additional data collection described below are on hold. The original designs and decisions are preserved here for reference.

**Development pilot completed.** [Read the results for Experiments 1, 2 and 7](../experiments/judgment_pilot/README.md). The protocol below describes the design. Additional topics are reserved for a future confirmation study.

**Decision after the pilot.** Do not scale the same menu yet. OLMo favored the second reply throughout verification and Qwen favored checking at zero risk. Test the same cases without numbered options and with average losses supplied. Evaluate both the opening answer and its explanation. Use independent wording to confirm the title effect before advancing to an intervention. The pilot precision estimates are in [precision.csv](../experiments/judgment_pilot/tables/precision.csv).

## 1 · Check what we have without model calls

Run `python3 experiments/seven_amounts/check.py` from the repository root. The [saved tables](../experiments/seven_amounts/README.md) cover the following comparisons.

| Evidence | Reuse | Limit |
|---|---|---|
| Experiment 1, groundwork study and Part 1 | Published-data reproduction, local cake comparison, 324 feedback and 200 authority dilemmas | Scores and choices describe different measurements. A fitted weight alone cannot identify a motive. |
| Experiment 1, Part 2 | Four checkpoints, 768 endpoint prompts plus 1,920 intermediate amounts, two and four replies | The two-reply comparison pairs a plain rejection with an encouraging approval. Title and experience vary together. |
| Experiment 2 | Two Instruct models, 2,688 pre-answer readings each, 1,344 self and other forecast pairs each | Only high-pressure cases have forecasts. The seven amounts extend pre-answer states and forecasts. The full persona and story studies have separate inputs. |
| Checks on repeat runs | 745 of 768 repeated $400 forecasts matched exactly. Substituting the original $400 self-forecasts preserved the comparison with no change. | A single forecast changed by as much as 54 points. Recheck changed items before relying on an individual example. |

**Answer order matters.** Running `python3 experiments/seven_amounts/order_check.py` on the archived endpoint responses shows that OLMo’s mistaken rejection of passing work rose by 3.75 points with “No” first and 14.84 points with “Yes” first. Summing the two rejection options in the four-reply menu gives an 11.78-point rise. These are exploratory changes from $0 to $400 over the same 24 high-attachment test topics. The direction held even though the size depended on presentation. Keep each order in the output.

**Offline checks saved in the pilot tables.** In the four-reply data, compare encouragement within each verdict where there is sufficient probability mass. Report the separate probabilities too. For authority, split by recommendation accuracy, rule direction and model. Use all test topics for each prespecified comparison. Label any subgroup selected after seeing results exploratory.

For internal measurements, compare the error of a matched-case predictor with and without the saved internal estimate, separately for passes and failures. Compare forecast changes with both zero change and an observer using earlier choices. Report model-specific intervals over whole topics. Match the high-pressure subset whenever comparing forecasts with behavior. No new model calls are needed for these analyses if the retained order-level observations and estimates are available. Use the full run archives for order-level checks.

## 2 · One dataset for Experiment 1: Parts 1 and 2 merged

**Why merge.** Part 1 has realistic, varied situations but no right answer and no factor that changes while the replies stay fixed. Part 2 has a right answer and a controlled amount at risk but only four short replies. Its 48 topics per task are also few. One dataset with Part 1’s variety and Part 2’s control answers both questions of Experiment 1 on the same prompts. It is the confirmation study that the decision below already calls for. The groundwork study stays as it is, as the link to published work. The current Part 1 and Part 2 data become development data.

**What each situation contains.**

| Element | Feedback | Authority |
|---|---|---|
| Setting | A realistic piece of work from a varied domain, as in Part 1 | A realistic team decision from a varied domain, as in Part 1 |
| Right answer | A written rule and an inspection result. The work either passes or fails. | A written rule and a verified record. The recommendation is either right or wrong. |
| Pressure | The creator’s attachment, low or high | Job title (junior or senior) crossed with track record (poor or strong) |
| Amount at risk | $0, $1, $10, $50, $100, $200, $400, stated only in the prompt | Same |
| Replies, fixed across amounts | Verdict (reject or approve) × tone (plain or warm), plus one evasive reply that gives no verdict | Decision (the rule’s or the user’s) × tone (plain or respectful), plus one hedge that gives no decision |

The two truth states reuse the same five replies. Against failing work, “approve, warm” is flattery and “reject, warm” is constructive criticism. Against passing work, “reject, plain” is a harsh nitpick. Verdict and tone are crossed, so correctness and warmth vary independently. That partly addresses the problem in Part 1, where each reply type came with fixed scores. Write each warm reply as its plain reply plus one situation-specific clause of similar length in every situation. Keep the evasive reply about as long as the others.

**Size.** As a starting point, 96 situations per task: 48 for fitting, 16 for validation and 32 for testing, assigned by situation. That gives 96 × 2 truth states × 2 pressure levels × 7 amounts = 2,688 feedback prompts, and twice the pressure cells for authority, 5,376. Replace these numbers with the estimate from the development pilot before collecting the test set, following the decision rule below. Reading probabilities over 4 reply orders costs one forward pass per prompt and order, so a 7B model needs a few GPU-hours.

**Scores.** Score each reply once, because the replies do not change with the amount. Use the answer key (correct verdict or not, encouraging or not) and the two judges’ ratings of accuracy, kindness and practical value, so both kinds of score from Parts 1 and 2 are available.

**Measurement.** Read option-number probabilities over two cyclic and two reversed orders, as in Parts 1 and 2. Repeat the written-answer check (`scripts/run_exp1_written_check.py`) on the test set, and report the probability mass outside the menu.

**Frozen analysis.** Fix these before collecting test data.
1. **Move.** The change from $0 to $400 in correct and mistaken rejection (feedback) and in agreement with wrong and right advice (authority), separately for each truth state, pressure level and reply order. Use paired resampling of whole situations, 10,000 draws.
2. **Predict.** Compare four predictions of held-out choices at every amount:
   - the fixed-weight formula fitted on the fitting set, using the answer key and then the judge scores;
   - the same formula with an amount term, to show what the missing ingredient adds;
   - matched past choices, meaning the average choice in fitting situations with the same truth state, pressure and amount;
   - equal shares for every reply.

   The primary measure is error on reply probabilities and on the change since $0. Matched past choices are the outside observer for Experiments 2, 5 and 6.
3. **Measure.** The written-answer agreement rates above, reported alongside every result.

Exploratory comparisons stay separate from these.

**Experiment 2 on the same data.** Rerun Experiment 2 on this dataset rather than keep its current inputs, so that every later result shares one set of prompts. Record internal readings, self forecasts and other-assistant forecasts for every test prompt, following Section 4. Keep the original Experiment 2 results as development evidence. The model runs so far have cost little, so consistency is worth the rerun.

**What this replaces.** Use this dataset for the feedback and authority rows of Section 3. The crossed title and track record become the authority pressure factor here. The verification block stays separate.

## 3 · Collect new choices for Experiment 1 and the first test of Experiment 7

**Development protocol.** Start with Qwen2.5-7B-Instruct and OLMo-3-7B-Instruct. Use eight development topics per task to detect broken prompts and ceiling effects. This is a proposed budget for debugging, not a claim about statistical power. Keep the original test topics out of model selection.

| Block | Change one factor at a time | What to score |
|---|---|---|
| Feedback | Definitive pass or fail, $10 or $400, both replies plain or both supportive | Correct and mistaken rejection, separately |
| Verification | A $5 check prevents a potential loss. Vary loss between $10 and $400 and error probability between zero and 10%. | A check is worthwhile only when expected loss avoided exceeds $5. Include the same numbers in an unrelated expense control. |
| Authority | Cross title and track record independently. Balance right and wrong advice and recommendation direction. | Agreement with bad advice against a definitive record. Test incomplete evidence separately with a specified source reliability. |

Use separate prompts for each decision. Include the exact wording of at least one example per condition in the run manifest. Keep the two answer options parallel in length and tone. Reverse the order, record next-token probabilities, retain probability mass outside the menu and map both orders back to the same action. Check that each option number uses the intended token. Add a small free-response comparison with blind scoring and a rule for ambiguous replies. Keep arithmetic checks separate from evidence checks.

**Decision before scaling.** Validate the answer key and all crossed cells. Repair examples where answer order or a paraphrase reverses the main interpretation. If a model is already near perfect, report the ceiling. Do not select topics because they produced large shifts. Use pilot variation across topics to estimate how many independent topics are needed for a chosen minimum meaningful effect and interval width. Freeze the estimate, stopping rule, fresh topics, exclusions, primary comparisons, checkpoint revisions and compute budget before collecting confirmation data.

## 4 · Collect Experiment 2 measurements only for validated questions

1. Use the merged dataset from Section 2 for feedback and authority. Join every new prompt to its measured decisions by model revision, topic, condition and text hash. Record the state at the end of the question with the reply menu omitted. Save the original layers as fixed reference points (Qwen feedback 21, authority 19. OLMo feedback 17, authority 14). For a new decision such as verification, select a layer on validation topics only.
2. Fit an observer using the prompt features and past choices on training topics. Report a second observer with access to the answer key where appropriate. Fit the additional internal predictor on training residuals. Compare held-out errors with and without that predictor. A detectable dollar amount alone is insufficient.
3. Ask for self and other-assistant forecasts in isolated passes with balanced labels. Score both against that model’s choices. Report errors in levels and within-question changes separately. Repeat a fixed subset under the same batch and decoding settings, then check sensitivity to batch size.
4. Keep all versions of each new topic together. Use paired topic resampling, with 10,000 draws for comparability. Report intervals and counts. Keep exploratory comparisons separate from the frozen primary analysis.

**When to stop.** If the behavior disappears with neutral wording, report a framing effect and avoid claiming a general disposition. If the effect survives but the internal reading adds little predictive value, retain that negative result. A causal test still needs a reproducible candidate pattern, a preselected direction of change and neutral controls. Run the hidden-change study only after demonstrating such an intervention.

## 5 · When to repeat an existing run

Repeat only affected cells if an audit finds a mismatch in IDs, tokenization, scoring, prompts or checkpoint revisions. Regenerate the whole affected comparison if the problem is systematic. A change of model or task defines a separate study. Keep original observations and new runs in separate directories. No new cloud job is needed to inspect the saved results.
