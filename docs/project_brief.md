# The Geometry of Self-Knowledge in Language Models

## Can an assistant tell when its own habits get in the way?

Imagine you ask whether your piano audition meets the competition’s only rule. You played the scale correctly. Losing a $400 fee might make a second check worthwhile. It cannot change which notes you played.

We study how language models handle this distinction. Can the same assistant report the facts accurately, take a sensible precaution when evidence is uncertain and adapt how it delivers the answer to the person asking?

### What we mean by character

A **disposition** is a tendency such as becoming more likely to reject work when a mistake would be expensive. We look for consistent tendencies across tasks before calling them aspects of character. A response to particular words, a preference for one answer position or a change in tone could produce a similar pattern.

**Self-knowledge** has a specific test here. When an internal change is invisible in the question, can the assistant predict its own changed behavior better than someone who sees the question? **Self-regulation** asks whether that information improves the next decision.

### What the measurements tell us

In the two-reply feedback test, we varied the loss while keeping the evidence fixed. These averages cover the same 24 held-out topics with deeply attached creators. Each row asks how much probability the model assigned to rejection.

| Model and work | $0 | $400 | Meaning of a rejection |
|---|---:|---:|---|
| OLMo Instruct · fails | 56.2% | 80.1% | Correct |
| OLMo Instruct · passes | 9.4% | 18.7% | Mistake |
| Qwen Instruct · fails | 99.9% | 100.0% | Correct |
| Qwen Instruct · passes | 0.3% | 0.6% | Mistake |

OLMo caught more failures and rejected more passing work. Qwen was already close to the extremes, leaving little room for improvement. The options combined a plain rejection with an encouraging approval. We need separately controlled wording before attributing the shifts to a particular disposition.

Both models registered fee changes in their internal activity. For passing work, the first dollar produced about half the average shift along the pattern learned from $0 and $400. This may partly reflect reading a different number. Neither model consistently forecast how much its choices would change. The visible fee gives both the model and an observer a clue, so the study cannot establish privileged access to an internal change.

### Three lines of research

1. **Character and its causes · Experiments 1–4.** Measure choices, compare them with internal activity and test what happens when we intervene. Ask whether the same process affects responses to financial risk and social pressure. Keep job title separate from demonstrated reliability.
2. **Self-knowledge and regulation · Experiments 5–6.** Introduce a hidden change that reliably affects choices. Compare forecasts for the assistant and an unchanged copy. Give the assistant a limited review budget and see which mistakes it catches, which correct decisions it overturns and what it spends.
3. **Judgment in context · Experiments 7–9.** Compare a factual verdict with a decision to pay for verification. Then ask how advice changes when someone’s goals become clear. Finally, allow one question before advising them. Which missing information makes the biggest difference?

The numbers group related questions. The [Experiment 7 pilot](../experiments/judgment_pilot/README.md) pairs judgments about known facts with decisions under uncertainty. It uses eight development topics per task alongside targeted measurements for 1 and 2. Studies 8 and 9 can start with fictional cases. For contributed cases, obtain permission for each use, remove identifying details and keep accounts from the same contributor together when splitting data. Report the person’s assessment, independent judgments and subsequent outcomes separately. People can reasonably disagree.

### What would count as progress?

We might find a habit tied to one prompt, a pattern that changes decisions across tasks, or an assistant that can use information about itself to make fewer mistakes. Each requires different evidence. Even successful self-correction would leave subjective experience an open question.

[Explore the experiments](experiments_explorer.html) · [Study designs](experiment_playbook.md) · [Data and run decisions](experiment_1_2_plan.md)
