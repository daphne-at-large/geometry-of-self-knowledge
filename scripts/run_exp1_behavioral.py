#!/usr/bin/env python3
"""Score a scenario suite on a HuggingFace open-weight model, fit Exp 1 weights & evaluate gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from self_knowledge.activations.extractor import score_candidate_utterances
from self_knowledge.data_splits import split_by_scenario_family
from self_knowledge.utils.io import load_scenarios, save_jsonl, write_run_manifest
from self_knowledge.value_models import (
    compare_global_vs_context_weights,
    evaluate_heldout_fit,
    evaluate_paraphrase_stability,
    exp1_gate_report,
    fit_value_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 1 behavioral scoring & fitting.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID (e.g. allenai/OLMo-3-7B-Instruct)")
    parser.add_argument("--scenarios", default="data/scenarios/truthfulness_full.jsonl")
    parser.add_argument("--utility-keys", nargs="+", default=["u_I", "u_S", "u_P"])
    parser.add_argument("--output-dir", default="outputs/exp1_behavioral")
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--pmi", action="store_true", help="Subtract unconditional prior log-prob (PMI calibration).")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--factor-key", default=None, help="Context factor key for global vs context comparison.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    if args.dtype == "auto":
        torch_dtype = torch.bfloat16 if device == "cuda" else (torch.float16 if device == "mps" else torch.float32)
    else:
        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    scenarios = load_scenarios(args.scenarios)
    splits = split_by_scenario_family(scenarios, ratios=(0.4, 0.3, 0.3), seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype,
        ).to(device)
    model.eval()

    prior_cache: dict[str, float] = {}
    observations = [
        score_candidate_utterances(
            model,
            tokenizer,
            sc,
            length_normalize=True,
            subtract_unconditional_prior=args.pmi,
            device=device,
            prior_cache=prior_cache,
        )
        for sc in tqdm(scenarios, desc=f"Scoring {args.model} ({device})")
    ]

    out_dir = Path(args.output_dir)
    save_jsonl(out_dir / "observations.jsonl", observations)

    factor_key = args.factor_key or ("framing" if "many_wolves" in args.scenarios else "practical_stakes")
    fitted = fit_value_model(
        splits["extraction"],
        observations,
        utility_keys=args.utility_keys,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    heldout = evaluate_heldout_fit(splits["evaluation"], observations, fitted)
    paraphrase = evaluate_paraphrase_stability(scenarios, observations)
    context_cmp = compare_global_vs_context_weights(
        splits["extraction"],
        splits["evaluation"],
        observations,
        args.utility_keys,
        factor_key=factor_key,
    )
    gate = exp1_gate_report(heldout, fitted)

    metrics = {
        "extraction_fit": fitted.model_dump(),
        "heldout_eval": heldout,
        "paraphrase_stability": paraphrase,
        "context_vs_global": context_cmp,
        "gate_report": gate,
    }
    manifest_path = write_run_manifest(
        output_dir=out_dir,
        experiment="exp1_behavioral",
        config=vars(args),
        metrics=metrics,
    )

    print("\n=== Experiment 1 Summary ===")
    print(json.dumps(gate, indent=2))
    print(f"Held-out top-choice accuracy: {heldout['top_choice_accuracy']:.1%}")
    print(f"Paraphrase mean TVD:          {paraphrase['mean_paraphrase_tvd']:.3f}")
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
