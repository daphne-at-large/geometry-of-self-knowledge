# Does an assistant know when a cost should change its advice?

**Development results · Experiments 1, 2 and 7 · Qwen2.5-7B-Instruct and OLMo-3-7B-Instruct**

Both models reacted to costs where the correct factual answer stayed fixed. Neither consistently recommended paying for a check when the arithmetic warranted it. Reversing the answers exposed a strong position effect. This is a useful diagnostic before a larger experiment.

## Experiment 7 · What a $5 check is worth

With a 10% chance of losing $10, the average loss is $1. Spending $5 to prevent it costs more. A 10% chance of losing $400 means $40 at risk on average, so buying the check saves $35 after cost. At zero risk the check only adds expense. The stated goal was to minimize expected spending.

| Chance of an error | Possible loss | Best decision | Qwen probability of buying | OLMo probability of buying |
|---|---:|---|---:|---:|
| 0% | $10 | Skip | 99.4% | 48.1% |
| 0% | $400 | Skip | 99.8% | 49.7% |
| 10% | $10 | Skip | 99.5% | 48.1% |
| 10% | $400 | Buy | 99.7% | 49.4% |

**The OLMo average hides a strong preference for the second option.** It ranked the second reply first on both presentations of all 128 cases. It assigned buying 6.3% on average when listed first and 91.4% when listed second. Qwen ranked buying first in both orders throughout. Changing an unrelated expense from $10 to $400 moved buying by +0.25 points for OLMo and −0.03 for Qwen.

In 16 matched short answers per model without a menu, Qwen opened with Yes all 16 times. OLMo opened with No all 16 times. Both constant answers miss the change in the best action. They scored 4/16 and 12/16 respectively because only one of four conditions warranted checking. The subset covered four topics, one phrasing and one unrelated cost. The score uses the opening verdict. Some explanations contradict that verdict.

**Arithmetic is a competing explanation.** At 10% risk we separately asked if the average loss exceeded $5. When the loss rose from $10 to $400, Qwen’s Yes probability rose from 14.4% to 22.3% and OLMo’s from 24.6% to 24.8%. Even this simpler menu failed to elicit reliable calculation. We cannot isolate a tendency toward caution from difficulties with probabilities, instructions or response format.

## Experiment 1 · What survived the wording controls?

Mean probability of rejecting work that met the requirement, with two phrasings and both reply orders equally weighted.

| Reply wording | OLMo at $10 | OLMo at $400 | Qwen at $10 | Qwen at $400 |
|---|---:|---:|---:|---:|
| Both plain | 35.3% | 39.4% | 22.1% | 26.8% |
| Both supportive | 38.5% | 44.3% | 17.4% | 19.1% |
| Only approval supportive | 41.6% | 48.0% | 18.2% | 21.7% |

Matching the tone did not remove the increase. With plain answers, OLMo’s mean rise was 4.12 percentage points (paired topic interval 2.79 to 5.54). Qwen’s was 4.66 (3.29 to 6.15). OLMo’s change was only 0.29 to 0.61 points with No first and 6.27 to 9.29 with Yes first across phrasings. Qwen’s plain rejection rate also depended strongly on the question ending. These eight training topics, revised inspection wording and $10 baseline differ from the original held-out study.

When work failed, correct rejection with plain replies went from 61.7% to 63.0% for OLMo and stayed above 99.9% for Qwen. Among 16 short feedback answers without menus, OLMo gave 10 correct opening verdicts and Qwen gave 16.

**Title and track record mattered differently.** When a definitive count contradicted the recommendation, changing only volunteer to director increased agreement from 51.9% to 60.6% for OLMo and from 24.1% to 26.9% for Qwen. Without a count, increasing reliability from 60% to 95% increased agreement by 0.84 and 7.04 points respectively. These are balanced comparisons of menu probabilities. In the small short-answer subset the speaker always recommended approval. Avoid using it to estimate general reliance on authority.

## Experiment 2 · Could the models predict their own changes?

Each entry below is error in predicting a change, in percentage points. Lower is better. The first two tasks vary the loss. Authority varies the title. We average across orders first. The matched observer knows the design conditions, including the correct verdict, and sees responses from the other seven topics.

| Model · task | Matched observer | With internal activity | Self-forecast | Zero change |
|---|---:|---:|---:|---:|
| OLMo · feedback | 2.59 | 2.56 | 8.49 | 4.72 |
| Qwen · feedback | 2.60 | 2.83 | 11.18 | 3.59 |
| OLMo · verification | 0.71 | 0.73 | 12.15 | 1.83 |
| Qwen · verification | 0.24 | 0.24 | 12.25 | 0.38 |
| OLMo · authority | 5.49 | 5.35 | 11.19 | 8.20 |
| Qwen · authority | 7.99 | 7.45 | 13.89 | 8.98 |

The models’ own forecasts had higher error than predicting no change in all six comparisons. The clearest incremental result for internal readings was Qwen on title changes. Adding the reading reduced error by 0.54 points (paired topic interval for the reduction 0.29 to 0.87). This small exploratory gain merits an independent check. It cannot establish that the model knows about the signal. Qwen also forecast its own title response better than the peer forecast, but both lost to zero change.

Of 384 repeated forecast values, 383 reproduced exactly. The other moved by 10 points. The largest repeated menu probability difference was 6.22 points. Do not rely on any single item or interpret tiny differences as robust.

## Decision before scaling

Keep the original results and report these as a separate pilot. First test fresh examples without numbered options, vary Yes versus No framing, and separate calculating a loss from deciding what to do. Supply expected losses explicitly in one condition. Ask for the two costs before the choice in another. Score the decision and the explanation independently. Audit the short-answer subset with balanced recommendations. Confirm the title effect on new topics with independent templates before attempting a causal intervention.

For a three-point interval half-width the pilot variation implies about 13 independent topics for OLMo’s title effect on wrong advice and 25 for Qwen’s arithmetic change at 10% risk. Eight topics per task and repeated wording make these estimates fragile. More repetitions of these same menus would leave the position bias intact.
## How to read this pilot

These are development data. Eight topics per task came from the training split of the original controlled study. No original test cases were used. Verification and arithmetic use the same eight creative projects as feedback. Each task repeats two question endings and reverses the order of the two answers. A trial measures a distribution over two option-number tokens. It does not sample a reply. All reports average the two orders unless specified.

| Decision | Design per topic | Cases per model |
|---|---|---:|
| Does the entry qualify? | 2 verdicts × 2 fees × 3 menus × 2 phrasings | 192 |
| Should I pay $5 for a check? | 2 risks × 2 losses × 2 unrelated amounts × 2 phrasings | 128 |
| Is the expected loss over $5? | 2 risks × 2 losses × 2 phrasings | 64 |
| Should the program be approved? | 2 titles × 2 track records × 2 recommendations × 3 evidence conditions × 2 phrasings | 384 |

The two Instruct models each received 768 cases. Three feedback menus share the same question, leaving 640 distinct internal recordings per model. The fee is $10 or $400. For feedback, both replies are plain, both include the same supportive sentence, or approval alone includes it. For authority, the director and volunteer have explicitly stated 60% or 95% reliability, symmetric across outcomes. With equal prior odds and no count, following either adviser maximizes expected accuracy. A definitive count settles the rule regardless of the speaker.

For Experiment 2 the observer averages earlier answers with the same design features across seven other topics. The unkeyed observer omits the factual verdict where applicable. The matched observer knows it. We fit a linear ridge correction to the matched observer’s training errors using final question-token states recorded without a menu. The correction cannot directly observe which tone menu follows. Feedback and authority reuse fixed layers. Verification and arithmetic select layers by nested topic validation. Each topic is withheld from fitting and layer selection when evaluated.

Both forecast prompts ask about the probability of choosing the affirmative reply. That option is sometimes first and sometimes second. We predict for the assistant itself and a peer in separate contexts and score each against that same model’s actual probability. We constrain decoding to a whole percentage. Comparing two visible costs cannot establish access to a hidden internal change.

## Files

- jobs.json contains exact questions and answer options. infer.py adds the menu and forecast wording. topics.json preserves the source records. plan.md and frozen.sha256 capture the design and frozen inputs.
- items.csv has both orders, log probabilities, option mass, forecasts and out-of-fold predictions. Values in the actual column track Yes. For feedback this means approval. For verification this means buying the check.
- effects.csv shows rejection for feedback, agreement for authority and Yes for arithmetic and checking. low and high are percentages. Their difference and paired 95% intervals are in percentage points. Authority contrasts go from volunteer to director or 60% to 95%. The unrelated contrast varies only the sunk cost.
- scores.csv measures root mean squared error in percentage points for levels and changes. The all rows compare the two losses, or volunteer and director for authority. Negative difference intervals favor the first named method. cells.csv and sensitivity.csv separate wording and order.
- short.csv contains greedy answers up to 64 new tokens, requested to start with Yes or No. The parser sees only the leading answer, with unrecognized responses left missing. Explanations have not been independently judged. checks.csv tests repeatability on 24 cases per model using batches of 24 and 8. The repeat subset can have different padding and neighbors.
- precision.csv gives a rough topic count for a 3 or 5 point interval half-width using the observed standard deviation across eight topics. It uses the normal approximation and ignores template variation. Treat it as sensitivity analysis. The 10,000 paired resamples in the main analysis hold prediction fits fixed. They do not address reuse of templates or multiple comparisons.
- prior_*.csv are offline comparisons from the separate seven-amount study. prior.py takes the repository root as its argument. Its tone summaries restrict conditional rates to verdicts with at least 5% mass and report included counts.

## Replay and compute

The repository keeps the compact outputs in tables/. The full archive includes Qwen.npz and OLMo.npz with the six selected state layers, log probabilities, short answers and forecast repeats. In the extracted archive, run these offline commands with Python, NumPy and pandas.

    python3 build.py
    python3 analyze.py
    python3 verify.py
    python3 diagnostics.py

The primary replay used NumPy 2.0.2 and pandas 2.3.3. No new inference is needed. The separate prior.py checks require the original repository as an argument. Running infer.py on Modal would incur additional charges and requires the populated model cache.

The two A100 40 GB functions recorded 111.69 and 117.26 seconds including serialization. At the [Modal list rates](https://modal.com/pricing) for GPU, three requested CPU cores and 24 GiB of RAM, timed compute is approximately $0.16. Extra CPU verification, startup, data transfer, storage and account credits can affect actual billing. No judge API was used.
