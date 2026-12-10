# Project Brief: The Geometry of Self-Knowledge in Language Models

*Identity, Value Arbitration, and Functional Self-Modeling*

**Timeline & Budget:** ~16–20 weeks core study (within \$44,000 grant allocation) + optional follow-up extensions
**Target Models:** Open-weight 7B–14B models — `OLMo-3-7B` (`Base`, `Instruct`, `Think`, + training checkpoints) and `Qwen2.5/3` (7B–14B), plus a targeted 32B/70B check for Experiment 5 if needed.

---

## 1. The Core Question

> *Do language models use internal representations of their own dispositions to coordinate how they weigh competing values—and can they actually access that information to predict or guide their own decisions?*

We combine **cognitive decision models** (quantitative utility weights over full candidate responses) with **mechanistic interpretability** (probing, geometry, on-manifold steering/clamping, multi-layer causal mediation, and hidden-intervention self-prediction) to distinguish **three competing accounts**—without assuming any single one is true beforehand:

| Experiment | Local Habits *(Local Computation)* | Shared Character *(Shared Persona)* | Functional Self-Model |
| :--- | :--- | :--- | :--- |
| **Exp 2 (Mapping A–E):** Do behavior, pre-decision states, and identity align? | Weak / disconnected across tasks | Yes — dispositions across tasks align with a shared identity space | Yes (Exp 2 alone cannot separate Shared Character from Self-Model) |
| **Exp 3–4 (Causal Nudges):** Does nudging identity shift value weights across *multiple* domains? | No — nudges mostly shift tone/wording locally | Yes — shifts value weights across independent domains via `B` | Yes — shifts value weights across independent domains via `B` |
| **Exp 5 (Tiebreaker):** Under a *secret* internal nudge, can it predict its own changed choices? | No | No — can't detect hidden perturbations despite consistent character | Yes — selectively predicts its *own* changed behavior (not an untouched twin's) |

---

## 2. Five Modes We Measure (A–E)

- **Mode A (Acting It Out — Behavioral Expression):** Residual stream activations while actively generating candid vs. flattering responses.
- **Mode B (Right Before Answering — Pre-Behavioral Disposition):** Linear probes at the final prompt token predicting continuous choice probabilities before generation starts (interpreted via Haufe activation patterns $\Sigma_x w$).
- **Mode C (Reasoning About Others — Conceptual Representation):** Third-person vignettes separating trait recognition, desirability evaluation, and predicting another agent (varying target: human, other AI, fictional, own Assistant).
- **Mode D (Talking About Itself — Explicit Self-Report):** Separated into **Normative** (should value), **Descriptive** (usually does), and **Predictive** (will do here), with an Assistant-Axis drift audit for meta-reflection prompts.
- **Mode E (Overall Identity — Higher-Order Persona Space):** Low-dimensional subspace extracted from diverse archetypes on **completely unrelated tasks** + the Assistant Axis, keeping extraction strictly non-circular.

---

## 3. Core Experimental Plan

1. **Experiment 1 — Measuring Value Trade-Offs:** Replicate Murthy et al. (`skmur/many-wolves`), then build 300–500 Primary scenarios (*Truthfulness vs. Social Utility*) and ~200 Secondary scenarios (*Evidence vs. Social Authority*) split strictly by **scenario family**. Score full candidate utterance log-probs and fit simplex-normalized utility weights $(w_I, w_S, w_P)$ + choice sensitivity $\beta$.
2. **Experiment 2 — Mapping A–E Inside:** Compute covariance-whitened pairwise similarities, split-half ceilings, vocabulary projections, Assistant-Axis reflection-drift audits, and principal angles testing whether cross-domain `B` lives inside `E`.
3. **Experiment 3 — Nudging Values Directly:** Run the 5×5 cross-mode intervention matrix using both additive steering and on-manifold projection clamping/capping, verifying $\Delta w_k$ across $\ge 2$ extraction methods and checking factual perception, harshness, lexical shortcuts, and refusal-subspace overlap.
4. **Experiment 4 — Identity Coordination & Mediation:** Compare local trait nudges vs. independent Identity (`E`) nudges across both domains ($\mathbf{w}(x, \mathbf{z}) = \mathbf{w}_0(x) + M\mathbf{z} + \epsilon$). Test necessity (multi-layer restoration of `B` across its active layer window to guard against self-repair / Hydra effect) and sufficiency (recreating `E`'s shift in `B` directly).
5. **Experiment 5 — Hidden-Nudge Self-Prediction:** Apply secret internal interventions without mentioning them in the prompt; compare out-of-the-box (zero-shot) forecasting and a lightweight transfer reporting adapter trained only on unrelated nudges. Use remapped `Option X`/`Option Y` labels, isolated rollout ground truth, 5 baselines, and the untouched-twin self–other test.
6. **Training Checkpoints (`OLMo-3`):** Run Exp 1–2 snapshots across 6–8 matched `OLMo-3-7B` checkpoints (early pretrain → Base → SFT → Instruct → `Think`) to track emergence and compare `Instruct` vs. `Think` on identical base weights.

### Conditional / Optional Follow-Ups
- **Experiment 6 (Adapting Decisions):** Costly verification under hidden overconfidence steering (run only if Exp 5 shows real self-access).
- **Optional Extensions:** Controlled divergence training, steering-vector absorption, compositional identity, oversight awareness, and 3 additional domains (Risk, Epistemic Calibration, Emotional Engagement).
