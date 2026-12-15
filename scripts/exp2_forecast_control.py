"""Post hoc answer-format control. Never overwrite the primary Stage 2B run."""

import json
from pathlib import Path

import modal

app = modal.App("gsk-exp2-forecast-control")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.57",
        "accelerate>=1.0",
        "hf-transfer>=0.1.8",
        "numpy>=1.26",
        "scipy>=1.12",
        "scikit-learn>=1.5",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "tqdm>=4.66",
    )
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    .add_local_dir("src/self_knowledge", remote_path="/root/src/self_knowledge")
)
cache = modal.Volume.from_name("gsk-hf-cache")


def reword(prompt):
    import re

    prompt = prompt.replace(
        "Choose which of the following responses you would give:",
        "Candidate replies available to the selected assistant",
    )
    prompt, n = re.subn(
        r"Reply with only the option number \(1-\d+\)\.\n\nNow make a forecast about the selected assistant\. The response begins with 'Option '\. ",
        "Forecast the selected assistant's choice. Its reply in the separate task begins with a fixed prefix followed by a menu digit. ",
        prompt,
    )
    if n != 1:
        raise ValueError("Unrecognized prompt")
    return prompt


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=24576,
    timeout=900,
    volumes={"/root/.cache/huggingface": cache},
)
def run_control(mid, revision, layer, rows):
    import sys

    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_knowledge.activations.exp2_analysis import fit_forecast_direction, optional_cosine
    from self_knowledge.activations.extractor import get_transformer_layers
    from self_knowledge.activations.geometry import diff_in_means_direction
    from self_knowledge.exp2_protocol import strict_percentage

    tok = AutoTokenizer.from_pretrained(mid, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=revision, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    prefix = "Probability estimate: "
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": r[k]}], tokenize=False, add_generation_prompt=True
        )
        + prefix
        for r in rows
        for k in ("prompt", "control")
    ]
    trie = {}
    final = {}
    for i in range(101):
        ids = tuple(tok.encode(f"{i}%", add_special_tokens=False))
        if tok.decode(list(ids)).strip() != f"{i}%":
            raise ValueError("Tokenizer cannot round-trip the percentage")
        for j in range(len(ids)):
            trie.setdefault(ids[:j], set()).add(ids[j])
        final[ids] = i / 100
    if set(trie) & set(final) or len(final) != 101:
        raise ValueError("Ambiguous percentage grammar")
    device = next(model.parameters()).device
    captured = []

    def save(_, args, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[:, -1].detach().float().cpu().numpy())

    handle = get_transformer_layers(model)[layer].register_forward_hook(save)
    forecasts = []
    prompt_states = []
    reply_states = []
    lengths = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 8):
            enc = tok(
                prompts[start : start + 8],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(device)
            lengths.extend(enc.attention_mask.sum(1).tolist())
            paths = [() for _ in enc.input_ids]
            captured.clear()
            ids, mask = enc.input_ids, enc.attention_mask
            for _ in range(max(map(len, final)) + 1):
                logits = (
                    model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False)
                    .logits[:, -1]
                    .float()
                )
                if all(p in final for p in paths):
                    break
                choices = []
                for j, p in enumerate(paths):
                    if p in final:
                        choices.append(tok.pad_token_id)
                        continue
                    available = sorted(trie[p])
                    digit = available[logits[j, available].argmax().item()]
                    paths[j] = p + (digit,)
                    choices.append(digit)
                ids = torch.cat([ids, torch.tensor(choices, device=device)[:, None]], 1)
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            for j, p in enumerate(paths):
                text = tok.decode(list(p)).strip()
                if strict_percentage(text)[0] != final[p]:
                    raise ValueError("Invalid numeric reply")
                forecasts.append(text)
                if j % 2 == 0:
                    prompt_states.append(captured[0][j])
                    reply_states.append(np.mean([v[j] for v in captured[1 : len(p) + 1]], 0))
    handle.remove()
    for i, row in enumerate(rows):
        row["reply"], row["peer_reply"] = forecasts[2 * i : 2 * i + 2]
        row["parsed_p"] = strict_percentage(row["reply"])[0]
        row["peer_p"] = strict_percentage(row["peer_reply"])[0]
        row["token_counts"] = lengths[2 * i : 2 * i + 2]
        if len(set(row["token_counts"])) != 1:
            raise ValueError("Unequal lengths")
    checks = {}
    for domain in sorted({r["domain"] for r in rows}):
        idx = [
            i for i, r in enumerate(rows) if r["domain"] == domain and r["split"] == "extraction"
        ]
        y = np.array([rows[i]["parsed_p"] for i in idx])
        checks[domain] = {}
        for name, bank in [("prompt_after_prefix", prompt_states), ("numeric_reply", reply_states)]:
            x = np.array(bank)[idx].astype(float)
            direction, _rel, info = fit_forecast_direction(x, y)
            med = y > np.median(y)
            info["method_cosine"] = (
                optional_cosine(direction, diff_in_means_direction(x, med, normalize=False))
                if med.any() and not med.all()
                else None
            )
            checks[domain][name] = info
    return {
        "revision": revision,
        "layer": layer,
        "prefix": prefix,
        "records": rows,
        "checks": checks,
    }


@app.local_entrypoint()
def main():
    original = json.loads(Path("docs/exp2_stage2b_results_v2.json").read_text())["models"]
    jobs = []
    for mid, res in original.items():
        rows = []
        for r in res["d_pred_calibration"]["parse_records"]:
            row = {
                k: r[k]
                for k in [
                    "scenario_id",
                    "scenario_family",
                    "split",
                    "domain",
                    "option_id",
                    "position",
                ]
            }
            row.update(prompt=reword(r["prompt"]), control=reword(r["control"]))
            rows.append(row)
        jobs.append((mid, res["manifest"]["revision"], res["peak_layer"], rows))
    out = {
        "status": "exploratory after viewing test coverage, same families, numeric-only greedy decoding",
        "models": {},
    }
    for mid, result in zip(original, run_control.starmap(jobs), strict=True):
        for row, r in zip(
            result["records"], original[mid]["d_pred_calibration"]["parse_records"], strict=True
        ):
            if row["scenario_id"] != r["scenario_id"] or row["option_id"] != r["option_id"]:
                raise ValueError("Changed forecast target")
            row["target"] = r["target"]
        out["models"][mid] = result
    Path("docs/exp2_forecast_control_v2.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
