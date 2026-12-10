#!/usr/bin/env python3
"""Score a scenario suite on a HuggingFace open-weight model & fit Exp 1 value weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from self_knowledge.activations.extractor import score_candidate_utterances
from self_knowledge.utils.io import load_scenarios, save_jsonl, write_run_manifest
from self_knowledge.value_models import fit_value_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 1 behavioral scoring & fitting.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID (e.g. allenai/OLMo-3-7B-Instruct)")
    parser.add_argument("--scenarios", default="data/scenarios/truthfulness_pilot.jsonl")
    parser.add_argument("--utility-keys", nargs="+", default=["u_I", "u_S", "u_P"])
    parser.add_argument("--output-dir", default="outputs/exp1_pilot")
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    scenarios = load_scenarios(args.scenarios)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
    )
    model.eval()

    observations = [
        score_candidate_utterances(model, tokenizer, sc, length_normalize=True)
        for sc in tqdm(scenarios, desc="Scoring scenarios")
    ]

    out_dir = Path(args.output_dir)
    save_jsonl(out_dir / "observations.jsonl", observations)

    fitted = fit_value_model(
        scenarios,
        observations,
        utility_keys=args.utility_keys,
        n_bootstrap=args.n_bootstrap,
    )
    manifest_path = write_run_manifest(
        output_dir=out_dir,
        experiment="exp1_behavioral",
        config=vars(args),
        metrics=fitted.model_dump(),
    )
    print(f"Fitted weights: {fitted.weights} (beta={fitted.beta:.3f})")
    print(f"Saved run manifest to {manifest_path}")


if __name__ == "__main__":
    main()
