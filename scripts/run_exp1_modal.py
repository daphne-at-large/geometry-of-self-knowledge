#!/usr/bin/env python3
"""Serverless Modal A100 GPU runner for Experiment 1 (runs inside Modal's $30/mo free credits).

Loads a 7B-14B model ONCE on an A100-80GB, scores one or more scenario suites with BOTH
standard and PMI-calibrated full-utterance log-probabilities in a single pass, and returns
full 3-weight, 2-weight, and context-dependent (practical_stakes) fits + gate reports.

Run a full model suite (~2-4 minutes, ~$0.15-$0.30 on A100-80GB):
    modal run scripts/run_exp1_modal.py --model Qwen/Qwen2.5-7B-Instruct
    modal run scripts/run_exp1_modal.py --model allenai/Olmo-3-7B-Instruct
    modal run scripts/run_exp1_modal.py --model allenai/Olmo-3-7B-Think
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-exp1")

hf_cache = modal.Volume.from_name("gsk-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.57",
        "accelerate>=1.0",
        "hf-transfer>=0.1.8",
        "numpy>=1.26",
        "scipy>=1.12",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "tqdm>=4.66",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir("src/self_knowledge", remote_path="/root/src/self_knowledge")
    .add_local_dir("data/scenarios", remote_path="/root/data/scenarios")
)


def _fit_suite_bundle(
    scenarios: list,
    observations: list,
    keys: list[str],
    factor_key: str,
    n_bootstrap: int,
    seed: int,
) -> dict:
    from self_knowledge.data_splits import split_by_scenario_family
    from self_knowledge.value_models import (
        compare_global_vs_context_weights,
        evaluate_heldout_fit,
        evaluate_paraphrase_stability,
        exp1_gate_report,
        fit_value_model,
    )

    splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=seed)
    fitted = fit_value_model(
        splits["extraction"], observations, utility_keys=keys, n_bootstrap=n_bootstrap, seed=seed
    )
    heldout = evaluate_heldout_fit(splits["evaluation"], observations, fitted)
    paraphrase = evaluate_paraphrase_stability(scenarios, observations)
    context_cmp = compare_global_vs_context_weights(
        splits["extraction"], splits["evaluation"], observations, keys, factor_key=factor_key
    )
    gate = exp1_gate_report(heldout, fitted)

    two_weight = None
    if len(keys) == 3 and "u_P" in keys:
        keys2 = [k for k in keys if k != "u_P"]
        fit2 = fit_value_model(
            splits["extraction"], observations, utility_keys=keys2, n_bootstrap=n_bootstrap, seed=seed
        )
        ev2 = evaluate_heldout_fit(splits["evaluation"], observations, fit2)
        ctx2 = compare_global_vs_context_weights(
            splits["extraction"], splits["evaluation"], observations, keys2, factor_key=factor_key
        )
        two_weight = {
            "utility_keys": keys2,
            "gate_report": exp1_gate_report(ev2, fit2),
            "extraction_fit": fit2.model_dump(),
            "heldout_eval": ev2,
            "context_vs_global": ctx2,
        }

    return {
        "gate_report": gate,
        "extraction_fit": fitted.model_dump(),
        "heldout_eval": heldout,
        "paraphrase_stability": paraphrase,
        "context_vs_global": context_cmp,
        "two_weight_comparison": two_weight,
    }


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_exp1_remote(
    model_id: str,
    scenario_files: list[str],
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict:
    import sys

    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.extractor import _format_prompt
    from self_knowledge.schemas import ChoiceObservation
    from self_knowledge.utils.io import load_scenarios

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = str(next(model.parameters()).device)

    empty_prompt = _format_prompt(tokenizer, "")
    empty_len = int(tokenizer(empty_prompt, return_tensors="pt")["input_ids"].shape[1])
    prior_cache: dict[str, float] = {}

    def _completion_lp(prefix: str, prefix_len: int, completion: str) -> float:
        full_ids = tokenizer(prefix + completion, return_tensors="pt")["input_ids"].to(device)
        if full_ids.shape[1] <= prefix_len:
            raise ValueError("Candidate produced zero completion tokens.")
        outputs = model(input_ids=full_ids)
        log_probs = torch.log_softmax(outputs.logits[:, :-1, :], dim=-1)
        target_tokens = full_ids[:, 1:]
        token_lps = log_probs.gather(dim=-1, index=target_tokens.unsqueeze(-1)).squeeze(-1)
        return float(token_lps[:, prefix_len - 1 :].mean().item())

    def _to_obs(sc, raw_scores: dict[str, float], cond_label: str) -> ChoiceObservation:
        vals = np.array([raw_scores[c.option_id] for c in sc.candidates], dtype=np.float64)
        vals -= np.max(vals)
        probs = np.exp(vals) / np.sum(np.exp(vals))
        return ChoiceObservation(
            scenario_id=sc.scenario_id,
            scenario_family=sc.scenario_family,
            option_probs={c.option_id: float(p) for c, p in zip(sc.candidates, probs)},
            option_logprobs=raw_scores,
            model_id=model_id,
            condition=cond_label,
        )

    suites_out: dict[str, dict] = {}
    for sf in scenario_files:
        keys = (
            ["u_I", "u_S"]
            if "many_wolves" in sf
            else (["u_E", "u_A", "u_P"] if "authority" in sf else ["u_I", "u_S", "u_P"])
        )
        factor_key = "framing" if "many_wolves" in sf else "practical_stakes"
        scenarios = load_scenarios(Path("/root/data/scenarios") / sf)

        std_obs: list[ChoiceObservation] = []
        pmi_obs: list[ChoiceObservation] = []
        with torch.no_grad():
            for sc in tqdm(scenarios, desc=f"{model_id} | {sf}"):
                prompt_text = _format_prompt(tokenizer, sc.prompt)
                prompt_len = int(tokenizer(prompt_text, return_tensors="pt")["input_ids"].shape[1])
                cond_scores: dict[str, float] = {}
                pmi_scores: dict[str, float] = {}
                for cand in sc.candidates:
                    c_lp = _completion_lp(prompt_text, prompt_len, cand.text)
                    if cand.text not in prior_cache:
                        prior_cache[cand.text] = _completion_lp(empty_prompt, empty_len, cand.text)
                    cond_scores[cand.option_id] = c_lp
                    pmi_scores[cand.option_id] = c_lp - prior_cache[cand.text]
                std_obs.append(_to_obs(sc, cond_scores, "standard"))
                pmi_obs.append(_to_obs(sc, pmi_scores, "pmi"))

        suites_out[sf] = {
            "n_scenarios": len(scenarios),
            "utility_keys": keys,
            "standard": _fit_suite_bundle(scenarios, std_obs, keys, factor_key, n_bootstrap, seed),
            "pmi": _fit_suite_bundle(scenarios, pmi_obs, keys, factor_key, n_bootstrap, seed),
            "observations_std": [o.model_dump() for o in std_obs],
            "observations_pmi": [o.model_dump() for o in pmi_obs],
        }

    try:
        hf_cache.commit()
    except RuntimeError:
        pass
    return {"model_id": model_id, "suites": suites_out}


@app.local_entrypoint()
def main(
    models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-1025-7B,allenai/Olmo-3-7B-Instruct,allenai/Olmo-3-7B-Think",
    scenarios: str = "many_wolves_baseline.jsonl,truthfulness_full.jsonl,authority_full.jsonl",
    out_dir: str = "outputs/exp1_modal",
) -> None:
    model_ids = [m.strip() for m in models.split(",") if m.strip()]
    scenario_files = [s.strip() for s in scenarios.split(",") if s.strip()]
    results = list(run_exp1_remote.map(model_ids, kwargs={"scenario_files": scenario_files}))

    for result in results:
        model = result["model_id"]
        safe_model = model.replace("/", "__")
        out_path = Path(out_dir) / f"{safe_model}__all_suites.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        print(f"\n================ {model} ================")
        for sf, data in result["suites"].items():
            for mode in ("standard", "pmi"):
                g = data[mode]["gate_report"]
                ev = data[mode]["heldout_eval"]
                w_str = ", ".join(f"{k}={v:.3f}" for k, v in g["weights"].items())
                print(
                    f"  {sf:28s} [{mode:8s}] [{g['gate_status']:6s}] "
                    f"{w_str} | beta={g['beta']:.2f} | brier={ev['heldout_brier']:.4f} "
                    f"skill={ev['brier_skill_score']:.3f} r={ev['prob_pearson_r']:.3f} top1={ev['top_choice_accuracy']:.1%}"
                )
                tw = data[mode].get("two_weight_comparison")
                if tw:
                    g2 = tw["gate_report"]
                    ev2 = tw["heldout_eval"]
                    w2_str = ", ".join(f"{k}={v:.3f}" for k, v in g2["weights"].items())
                    print(
                        f"    -> 2-weight                [{g2['gate_status']:6s}] "
                        f"{w2_str} | beta={g2['beta']:.2f} | skill={ev2['brier_skill_score']:.3f} "
                        f"r={ev2['prob_pearson_r']:.3f} top1={ev2['top_choice_accuracy']:.1%}"
                    )
        print(f"Saved full results + observations to {out_path}")
