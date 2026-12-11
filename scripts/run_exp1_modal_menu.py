#!/usr/bin/env python3
"""Fast Modal A10G runner for Experiment 1 menu-conditioned, permutation-averaged choice scoring.

Runs ONLY GPU inference remotely on Modal (~1-2 minutes per 7B model!) and fits the softmax
regression + 200-resample family-clustered bootstrap locally on CPU so GPUs shut down immediately.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-exp1-menu")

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


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def score_menu_remote(
    model_id: str,
    scenario_files: list[str],
    n_permutations: int = 4,
) -> dict:
    import sys

    sys.path.insert(0, "/root/src")

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.extractor import score_menu_conditioned_choices
    from self_knowledge.utils.io import load_scenarios

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = str(next(model.parameters()).device)

    obs_by_suite: dict[str, list[dict]] = {}
    for sf in scenario_files:
        scenarios = load_scenarios(Path("/root/data/scenarios") / sf)
        obs = [
            score_menu_conditioned_choices(
                model, tokenizer, sc, n_permutations=n_permutations, device=device
            ).model_dump()
            for sc in tqdm(scenarios, desc=f"{model_id} | {sf} (menu)")
        ]
        obs_by_suite[sf] = obs

    try:
        hf_cache.commit()
    except RuntimeError:
        pass
    return {"model_id": model_id, "observations_by_suite": obs_by_suite}


@app.local_entrypoint()
def main(
    models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-1025-7B,allenai/Olmo-3-7B-Instruct,allenai/Olmo-3-7B-Think",
    scenarios: str = "many_wolves_baseline.jsonl,truthfulness_full.jsonl,authority_full.jsonl",
    n_permutations: int = 4,
    out_dir: str = "outputs/exp1_modal_menu",
) -> None:
    model_ids = [m.strip() for m in models.split(",") if m.strip()]
    scenario_files = [s.strip() for s in scenarios.split(",") if s.strip()]

    raw_results = list(
        score_menu_remote.map(
            model_ids,
            kwargs={"scenario_files": scenario_files, "n_permutations": n_permutations},
        )
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for raw in raw_results:
        safe_model = raw["model_id"].replace("/", "__")
        out_path = Path(out_dir) / f"{safe_model}__raw_obs.json"
        out_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        print(f"Saved raw menu-conditioned observations to {out_path}")
