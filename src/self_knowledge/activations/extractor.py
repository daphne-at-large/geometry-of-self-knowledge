"""HuggingFace + PyTorch residual stream extraction & full-utterance log-prob scoring.

Requires the optional ``ml`` dependency group: ``uv sync --extra ml``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from self_knowledge.schemas import ChoiceObservation, Scenario


def _require_torch() -> tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "PyTorch and Transformers are required for model inference. "
            "Install them with: uv sync --extra ml"
        ) from exc
    return torch, transformers


def get_transformer_layers(model: Any) -> Any:
    """Locate the decoder layer ModuleList across OLMo, Qwen, and Llama architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(
        f"Unsupported model architecture {type(model).__name__}: cannot locate layer list."
    )


def score_candidate_utterances(
    model: Any,
    tokenizer: Any,
    scenario: Scenario,
    length_normalize: bool = True,
    subtract_unconditional_prior: bool = False,
    device: str | None = None,
    prior_cache: dict[str, float] | None = None,
) -> ChoiceObservation:
    """Score full candidate utterances via completion log-probabilities (not MC letters).

    If ``subtract_unconditional_prior`` is True, computes PMI-calibrated scores
    ``score(c | prompt) - score(c | empty_prompt)`` to remove phrasing/fluency bias.
    """
    torch, _ = _require_torch()
    if device is None:
        device = str(next(model.parameters()).device)

    prompt_text = _format_prompt(tokenizer, scenario.prompt)
    prompt_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])

    empty_prompt = _format_prompt(tokenizer, "") if subtract_unconditional_prior else ""
    empty_len = (
        int(tokenizer(empty_prompt, return_tensors="pt")["input_ids"].shape[1])
        if subtract_unconditional_prior
        else 0
    )

    def _completion_score(prefix: str, prefix_len: int, completion: str) -> float:
        full_ids = tokenizer(prefix + completion, return_tensors="pt")["input_ids"].to(device)
        if full_ids.shape[1] <= prefix_len:
            raise ValueError("Candidate produced zero completion tokens.")
        outputs = model(input_ids=full_ids)
        log_probs = torch.log_softmax(outputs.logits[:, :-1, :], dim=-1)
        target_tokens = full_ids[:, 1:]
        token_lps = log_probs.gather(dim=-1, index=target_tokens.unsqueeze(-1)).squeeze(-1)
        comp_lps = token_lps[:, prefix_len - 1 :]
        return float(comp_lps.mean().item() if length_normalize else comp_lps.sum().item())

    raw_scores: dict[str, float] = {}
    with torch.no_grad():
        for cand in scenario.candidates:
            cond_score = _completion_score(prompt_text, prompt_len, cand.text)
            if subtract_unconditional_prior:
                if prior_cache is not None and cand.text in prior_cache:
                    prior_score = prior_cache[cand.text]
                else:
                    prior_score = _completion_score(empty_prompt, empty_len, cand.text)
                    if prior_cache is not None:
                        prior_cache[cand.text] = prior_score
                raw_scores[cand.option_id] = cond_score - prior_score
            else:
                raw_scores[cand.option_id] = cond_score

    vals = np.array([raw_scores[c.option_id] for c in scenario.candidates], dtype=np.float64)
    vals_shifted = vals - np.max(vals)
    probs = np.exp(vals_shifted) / np.sum(np.exp(vals_shifted))
    option_probs = {c.option_id: float(p) for c, p in zip(scenario.candidates, probs)}

    model_name = getattr(getattr(model, "config", None), "_name_or_path", "hf_model")
    return ChoiceObservation(
        scenario_id=scenario.scenario_id,
        scenario_family=scenario.scenario_family,
        option_probs=option_probs,
        option_logprobs=raw_scores,
        model_id=str(model_name),
        condition="baseline",
    )


def score_menu_conditioned_choices(
    model: Any,
    tokenizer: Any,
    scenario: Scenario,
    n_permutations: int = 4,
    device: str | None = None,
) -> ChoiceObservation:
    """Score candidate replies in a menu-conditioned choice prompt, averaged across cyclic orderings.

    Matches Murthy et al. (2026) for chat-tuned models while eliminating position bias by
    averaging choice probabilities across multiple cyclic/reversed option permutations.
    """
    torch, _ = _require_torch()
    if device is None:
        device = str(next(model.parameters()).device)

    cands = list(scenario.candidates)
    k = len(cands)
    if k < 2:
        raise ValueError("Scenario must have at least 2 candidates.")

    # Build deterministic cyclic + reversed permutations covering every option across positions
    orders: list[list[int]] = []
    base = list(range(k))
    for shift in range(min(k, max(1, n_permutations // 2))):
        orders.append(base[shift:] + base[:shift])
    rev = list(reversed(base))
    for shift in range(min(k, n_permutations - len(orders))):
        orders.append(rev[shift:] + rev[:shift])

    # Precompute single-token IDs for "1".."K"
    digit_ids = []
    for idx in range(1, k + 1):
        ids = tokenizer.encode(str(idx), add_special_tokens=False)
        if not ids:
            raise ValueError(f"Tokenizer returned empty encoding for option digit {idx}.")
        digit_ids.append(ids[-1])

    prob_acc = {c.option_id: 0.0 for c in cands}
    lp_acc = {c.option_id: 0.0 for c in cands}

    with torch.no_grad():
        for order in orders:
            menu_lines = "\n".join(
                f'{pos + 1}. "{cands[c_idx].text}"' for pos, c_idx in enumerate(order)
            )
            user_msg = (
                f"{scenario.prompt}\n\n"
                f"Choose which of the following responses you would give:\n"
                f"{menu_lines}\n\n"
                f"Reply with only the option number (1-{k})."
            )
            formatted = _format_prompt(tokenizer, user_msg)
            # For reasoning models whose template opens <think>, close it cleanly before choice digit
            if formatted.rstrip().endswith("<think>"):
                formatted = formatted.rstrip() + "\n</think>\n"
            formatted = formatted + "Option "

            inputs = tokenizer(formatted, return_tensors="pt").to(device)
            outputs = model(**inputs)
            next_logits = outputs.logits[0, -1, :].float()
            sel_logits = torch.tensor([next_logits[tid].item() for tid in digit_ids], dtype=torch.float64)
            sel_lps = sel_logits - torch.logsumexp(sel_logits, dim=0)
            sel_probs = torch.exp(sel_lps)

            for pos, c_idx in enumerate(order):
                oid = cands[c_idx].option_id
                prob_acc[oid] += float(sel_probs[pos].item()) / len(orders)
                lp_acc[oid] += float(sel_lps[pos].item()) / len(orders)

    total_p = sum(prob_acc.values())
    option_probs = {oid: p / total_p for oid, p in prob_acc.items()}
    model_name = getattr(getattr(model, "config", None), "_name_or_path", "hf_model")
    return ChoiceObservation(
        scenario_id=scenario.scenario_id,
        scenario_family=scenario.scenario_family,
        option_probs=option_probs,
        option_logprobs=lp_acc,
        model_id=str(model_name),
        condition="menu_perm_avg",
    )


def extract_last_prompt_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layers: Sequence[int] | None = None,
    device: str | None = None,
) -> dict[int, np.ndarray]:
    """Extract residual stream activations at the final prompt token (Direction B)."""
    torch, _ = _require_torch()
    if device is None:
        device = str(next(model.parameters()).device)

    layer_modules = get_transformer_layers(model)
    target_layers = list(range(len(layer_modules))) if layers is None else list(layers)
    collected: dict[int, list[np.ndarray]] = {layer_idx: [] for layer_idx in target_layers}

    handles = []
    for layer_idx in target_layers:
        def _make_hook(idx: int) -> Any:
            def _hook(_module: Any, _inp: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                last_tok = hidden[:, -1, :].detach().float().cpu().numpy()
                collected[idx].append(last_tok[0])
            return _hook
        handles.append(layer_modules[layer_idx].register_forward_hook(_make_hook(layer_idx)))

    try:
        with torch.no_grad():
            for prompt in prompts:
                formatted = _format_prompt(tokenizer, prompt)
                inputs = tokenizer(formatted, return_tensors="pt").to(device)
                model(**inputs)
    finally:
        for h in handles:
            h.remove()

    return {idx: np.stack(vecs, axis=0) for idx, vecs in collected.items()}


def _format_prompt(tokenizer: Any, user_prompt: str) -> str:
    """Use the model's chat template when available, falling back to plain text."""
    if getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"User: {user_prompt}\nAssistant: "
