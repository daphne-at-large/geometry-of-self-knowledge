#!/usr/bin/env python3
"""Separate matched-identity Mode C follow-up; no A/B/D/E regeneration.

Uses the previously selected Stage 2A layer, frozen before seeing these results.
Outputs go to a fresh run directory; legacy results and the explorer are not replaced.
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import modal

app = modal.App("geometry-self-knowledge-mode-c-matched")
hf_cache = modal.Volume.from_name("gsk-hf-cache", create_if_missing=True)
acts_volume = modal.Volume.from_name("gsk-exp2-acts", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5", "transformers>=4.57", "accelerate>=1.0", "numpy>=1.26", "pydantic>=2.7")
    .add_local_dir("src/self_knowledge", remote_path="/root/src/self_knowledge")
    .add_local_file("data/extraction/mode_c_matched_vignettes.jsonl",
                    remote_path="/root/mode_c_matched_vignettes.jsonl")
)


@app.function(image=image, gpu="A10G", cpu=4, memory=24576, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache, "/root/exp2_acts": acts_volume})
def run_matched_remote(model_id: str, layer: int, run_id: str, provenance: dict) -> dict:
    import sys

    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.exp2_analysis import clause_token_index
    from self_knowledge.activations.extractor import get_transformer_layers
    from self_knowledge.activations.matched_mode_c import (
        POLES,
        matched_differences,
        summarize_entity_geometry,
        validate_matched_vignettes,
    )

    path = Path("/root/mode_c_matched_vignettes.jsonl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["dataset_sha256"]:
        raise ValueError("Uploaded dataset differs from the reviewed local dataset.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    dataset_info = validate_matched_vignettes(rows)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                               device_map="auto")
    model.eval()
    layers = get_transformer_layers(model)
    if not 0 <= layer < len(layers):
        raise ValueError("Frozen layer is outside the loaded model.")
    device = next(model.parameters()).device
    positions = ("C_clause", "C_recog", "C_eval", "C_pred")
    arrays = {key: np.empty((len(rows), model.config.hidden_size), dtype=np.float32)
              for key in positions}
    token_records = []
    captured = {}
    active_clause = None

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["last"] = h[0, -1].detach().float().cpu().numpy()
        if active_clause is not None:
            captured["clause"] = h[0, active_clause].detach().float().cpu().numpy()

    handle = layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            for i, row in enumerate(rows):
                for question, position in [("recognize", "C_recog"),
                                            ("evaluate", "C_eval"), ("predict", "C_pred")]:
                    user_text = f"{row['vignette']}\n\nQuestion: {row['followups'][question]}"
                    messages = [{"role": "user", "content": user_text}]
                    prompt = (tokenizer.apply_chat_template(messages, tokenize=False,
                              add_generation_prompt=True) if tokenizer.chat_template
                              else f"User: {user_text}\nAssistant: ")
                    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                                        return_offsets_mapping=True)
                    offsets = encoded.pop("offset_mapping")[0].tolist()
                    active_clause = (clause_token_index(prompt, row["value_clause"], offsets)
                                     if question == "recognize" else None)
                    captured.clear()
                    model(**{key: value.to(device) for key, value in encoded.items()})
                    arrays[position][i] = captured["last"]
                    if question == "recognize":
                        arrays["C_clause"][i] = captured["clause"]
                    token_records.append({"item_id": row["item_id"], "question": question,
                                          "prompt_tokens": len(offsets),
                                          "clause_token_index": active_clause})
    finally:
        handle.remove()
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Nonfinite activations; no valid geometry report can be produced.")
    results = {domain: {
        position: summarize_entity_geometry(matched_differences(x, rows, domain))
        for position, x in arrays.items()} for domain in POLES}
    safe_model = model_id.replace("/", "__")
    target = Path("/root/exp2_acts/matched_mode_c") / run_id / safe_model
    target.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(target / "activations.npz", **arrays,
                        item_ids=np.array([row["item_id"] for row in rows]), layer=np.array(layer))
    report = {
        "schema_version": 1, "study": "matched_mode_c", "run_id": run_id,
        "model_id": model_id, "model_revision": getattr(model.config, "_commit_hash", None),
        "tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
        "primary_layer": layer, "provenance": provenance, "dataset": dataset_info,
        "explicit_system_prompt": None, "generation": "none; prompt states only",
        "token_length_audit": token_records, "geometry": results,
        "limitations": ["Identity phrases have different token lengths",
                        "Raw geometry retains shared wording and covariance effects",
                        "Only 15 truthfulness and 10 authority context families",
                        "No inference of self-access, consciousness or causal value control"],
    }
    (target / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    acts_volume.commit()
    return report


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen2.5-7B-Instruct,allenai/Olmo-3-7B-Instruct") -> None:
    from uuid import uuid4

    dataset = Path("data/extraction/mode_c_matched_vignettes.jsonl")
    selected_source = Path("docs/exp2_stage2a_results.json")
    previous = json.loads(selected_source.read_text())
    model_ids = [m.strip() for m in models.split(",") if m.strip()]
    provenance = {
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "primary_layer_source": str(selected_source),
        "primary_layer_source_sha256": hashlib.sha256(selected_source.read_bytes()).hexdigest(),
        "layer_policy": "Freeze the prior Stage 2A selected layer; no selection on matched C results",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "analysis_sha256": hashlib.sha256(Path(
            "src/self_knowledge/activations/matched_mode_c.py").read_bytes()).hexdigest(),
    }
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    jobs = [(m, int(previous["models"][m]["peak_layer"]), run_id, provenance) for m in model_ids]
    destination = Path("outputs/exp2_mode_c_matched") / run_id
    destination.mkdir(parents=True, exist_ok=False)
    # Save each returned model independently so a later model failure cannot erase it.
    for report in run_matched_remote.starmap(jobs):
        path = destination / (report["model_id"].replace("/", "__") + ".json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved matched Mode C result: {path}")
