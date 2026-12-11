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
