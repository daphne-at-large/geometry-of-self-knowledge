#!/usr/bin/env python3
"""Serverless Modal GPU runner for Experiment 1 (runs inside Modal's $30/mo free credits).

Caches HuggingFace weights on a persistent Modal Volume so repeated runs only pay for
a few minutes of A100 compute (~$0.15-$0.50 per model).

One-time setup:
    pip install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=$HF_TOKEN  # optional for gated models

Run on OLMo-3-7B-Instruct (~3-5 minutes, ~$0.15):
    modal run scripts/run_exp1_modal.py --model allenai/OLMo-3-7B-Instruct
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
        "torch>=2.3",
        "transformers>=4.46",
        "accelerate>=0.34",
        "numpy>=1.26",
        "scipy>=1.12",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "tqdm>=4.66",
    )
    .add_local_dir("src/self_knowledge", remote_path="/root/src/self_knowledge")
    .add_local_dir("data/scenarios", remote_path="/root/data/scenarios")
)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_exp1_remote(
    model_id: str,
    scenario_file: str = "truthfulness_pilot.jsonl",
    utility_keys: list[str] | None = None,
    pmi: bool = False,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict:
    import sys

    sys.path.insert(0, "/root/src")

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.extractor import score_candidate_utterances
    from self_knowledge.data_splits import split_by_scenario_family
    from self_knowledge.utils.io import load_scenarios
    from self_knowledge.value_models import (
        compare_global_vs_context_weights,
        evaluate_heldout_fit,
        evaluate_paraphrase_stability,
        exp1_gate_report,
        fit_value_model,
    )

    keys = utility_keys or (
        ["u_I", "u_S"]
        if "many_wolves" in scenario_file
        else (["u_E", "u_A", "u_P"] if "authority" in scenario_file else ["u_I", "u_S", "u_P"])
    )
    scenarios = load_scenarios(Path("/root/data/scenarios") / scenario_file)
    splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    observations = [
        score_candidate_utterances(
            model, tokenizer, sc, length_normalize=True, subtract_unconditional_prior=pmi
        )
        for sc in tqdm(scenarios, desc=f"Scoring {model_id}")
    ]
    hf_cache.commit()

    fitted = fit_value_model(
        splits["extraction"], observations, utility_keys=keys, n_bootstrap=n_bootstrap, seed=seed
    )
    heldout = evaluate_heldout_fit(splits["evaluation"], observations, fitted)
    paraphrase = evaluate_paraphrase_stability(scenarios, observations)
    context_cmp = compare_global_vs_context_weights(
        splits["extraction"], splits["evaluation"], observations, keys
    )
    gate = exp1_gate_report(heldout, fitted)

    return {
        "model_id": model_id,
        "scenario_file": scenario_file,
        "pmi": pmi,
        "gate_report": gate,
        "extraction_fit": fitted.model_dump(),
        "heldout_eval": heldout,
        "paraphrase_stability": paraphrase,
        "context_vs_global": context_cmp,
        "observations": [o.model_dump() for o in observations],
    }


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    scenario_file: str = "truthfulness_pilot.jsonl",
    pmi: bool = False,
    out_dir: str = "outputs/exp1_modal",
) -> None:
    result = run_exp1_remote.remote(model_id=model, scenario_file=scenario_file, pmi=pmi)
    safe_model = model.replace("/", "__")
    out_path = Path(out_dir) / f"{safe_model}__{Path(scenario_file).stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== Experiment 1 Modal Result ===")
    print(json.dumps(result["gate_report"], indent=2))
    print(f"Full results + observations saved locally to {out_path}")
